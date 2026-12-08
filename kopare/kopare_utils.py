from ngawari import vtkfilters
import vtk
import numpy as np
from scipy.ndimage import binary_propagation, distance_transform_edt, gaussian_filter, zoom
import logging
from skimage.filters import threshold_otsu
from skimage.measure import label
from skimage import img_as_float
from skimage.morphology import (
    ball,
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_opening,
    remove_small_objects,
)
from skimage.restoration import denoise_nl_means, estimate_sigma
import SimpleITK as sitk

logger = logging.getLogger("kopare")

# 6-connectivity: face neighbours only, so a diagonal skin gap cannot leak.
_STRUCT6 = np.zeros((3, 3, 3), dtype=np.uint8)
_STRUCT6[1, 1, 0] = _STRUCT6[1, 1, 2] = 1
_STRUCT6[1, 0, 1] = _STRUCT6[1, 2, 1] = 1
_STRUCT6[0, 1, 1] = _STRUCT6[2, 1, 1] = 1
_STRUCT6[1, 1, 1] = 1


def _resize_mask(mask: np.ndarray, out_shape: tuple[int, int, int]) -> np.ndarray:
    """Nearest-neighbour resize of a binary mask to an exact shape."""
    if mask.shape == out_shape:
        return mask.astype(bool)
    indexers = []
    for src, dst in zip(mask.shape, out_shape):
        idx = (np.arange(dst) * src / dst).astype(int)
        indexers.append(np.clip(idx, 0, src - 1))
    return mask[np.ix_(*indexers)].astype(bool)


def _estimate_air_and_tissue(image: np.ndarray) -> tuple[float, float]:
    """Return (air_level, soft_tissue_mode).

    Air is taken from the border face that is most consistently dark. Soft
    tissue is the mode of the upper half of the histogram, which on ZTE is the
    bright peak. Bone sits between the two and is not used as a threshold.
    """
    hi = image[image >= np.percentile(image, 55)]
    if hi.size == 0:
        hi = image.ravel()
    hist, edges = np.histogram(hi, bins=64)
    mode = float(0.5 * (edges[int(np.argmax(hist))] + edges[int(np.argmax(hist)) + 1]))

    faces = (
        image[0], image[-1],
        image[:, 0, :], image[:, -1, :],
        image[:, :, 0], image[:, :, -1],
    )
    face = min(faces, key=lambda slab: float(np.percentile(slab, 80)))
    if float(np.percentile(face, 50)) > 0.5 * mode:
        air = float(np.percentile(image, 1))
    else:
        air = float(np.percentile(face, 10))
    return air, mode


def _air_border_seeds(image: np.ndarray, seed_max: float) -> np.ndarray:
    """Seed flood fill only from borders that are mostly air.

    A cropped face through the head is mostly soft tissue. Seeding the few dark
    voxels on that face lets the flood enter cortical bone or a sinus that the
    field of view has cut through.
    """
    seeds = np.zeros(image.shape, dtype=bool)
    seeded = False
    # Axis-aligned faces, evaluated one at a time so a tissue crop plane is skipped.
    face_specs = (
        (0, 0, image[0]),
        (0, -1, image[-1]),
        (1, 0, image[:, 0, :]),
        (1, -1, image[:, -1, :]),
        (2, 0, image[:, :, 0]),
        (2, -1, image[:, :, -1]),
    )
    for axis, index, face in face_specs:
        dark_fraction = float(np.mean(face <= seed_max))
        if dark_fraction < 0.25 and float(np.percentile(face, 40)) > seed_max:
            continue
        dark = face <= seed_max
        if axis == 0:
            seeds[index] = dark
        elif axis == 1:
            seeds[:, index, :] = dark
        else:
            seeds[:, :, index] = dark
        seeded = True
    if not seeded:
        dark = image <= seed_max
        seeds[0] = dark[0]
        seeds[-1] = dark[-1]
        seeds[:, 0, :] = dark[:, 0, :]
        seeds[:, -1, :] = dark[:, -1, :]
        seeds[:, :, 0] = dark[:, :, 0]
        seeds[:, :, -1] = dark[:, :, -1]
    return seeds


def mask_external_air(image_array: np.ndarray,
                    n_iterations: int = 5,
                    n_largest_regions: int = 2,
                    spacing_mm: tuple[float, float, float] | None = None,
                    tissue_fraction: float = 0.45,
                    closing_mm: float = 5.0,
                    boundary_band_mm: float = 1.5,
                    rim_mm: float = 1.2,
                    rim_fraction: float = 0.78,
                    iso_mm: float = 1.0,
                    ) -> np.ndarray :
    """
    Mask external air in a ZTE volume.

    Soft tissue is bright and cortical bone is dark, so a low threshold alone
    follows bone and airways. The mask is instead the region reachable from
    air on the image border, blocked by a soft-tissue barrier. Narrow openings
    (nostrils, lips, ear canal) are closed on a coarse grid so the flood stays
    outside the head. Bone inside that barrier is never labelled air.

    A thin shell of partial-volume skin, brighter than the air threshold but
    still darker than soft tissue, is included so the air-tissue boundary does
    not invert into a bright rim. That shell is intensity-gated above the air
    threshold, so dark bone is not added.

    n_iterations and n_largest_regions are accepted for compatibility with
    earlier callers and are not used.

    Args:
        image_array: 3D ZTE volume. Air and bone are dark, soft tissue is bright.
        spacing_mm: voxel spacing along each array axis, in millimetres.
        tissue_fraction: where to place the soft-tissue barrier between the air
            level and the soft-tissue mode. Higher values include more of the
            partial-volume ramp and risk crossing thin skin.
        closing_mm: morphological closing radius used to seal airway openings.
        boundary_band_mm: how far inside the sealed surface the full-resolution
            air threshold may still claim voxels.
        rim_mm: thickness of the extra partial-volume shell, in millimetres.
        rim_fraction: upper intensity of that shell, as a fraction of the way
            from air to the soft-tissue mode. Must be greater than tissue_fraction.
        iso_mm: resolution of the coarse grid used for the tissue closing.

    Returns:
        int16 mask, 1 where the voxel is external air.
    """
    del n_iterations, n_largest_regions  # legacy arguments
    image = np.asarray(image_array, dtype=np.float32)
    if image.ndim != 3:
        raise ValueError("mask_external_air expects a 3D array")
    if spacing_mm is None:
        spacing = np.ones(3, dtype=np.float64)
    else:
        spacing = np.asarray(spacing_mm, dtype=np.float64)
        if spacing.shape != (3,) or np.any(spacing <= 0):
            raise ValueError(f"spacing_mm must be three positive values, got {spacing_mm}")

    air_level, tissue_mode = _estimate_air_and_tissue(image)
    if tissue_mode <= air_level:
        logger.warning("Soft-tissue peak is not above the air level; external air mask is empty")
        return np.zeros(image.shape, dtype=np.int16)
    tissue_fraction = float(np.clip(tissue_fraction, 0.2, 0.8))
    thr = air_level + tissue_fraction * (tissue_mode - air_level)
    seed_max = air_level + min(0.12, tissue_fraction * 0.5) * (tissue_mode - air_level)
    logger.info(
        "External air mask: air=%.2f tissue_mode=%.2f threshold=%.2f seed<=%.2f closing=%.1fmm",
        air_level, tissue_mode, thr, seed_max, closing_mm,
    )

    zoom_factors = spacing / float(iso_mm)
    small = zoom(image, zoom_factors, order=1)
    tissue = small > thr
    min_object = max(20, int(round(30.0 / (iso_mm ** 3))))
    tissue = remove_small_objects(tissue, min_size=min_object)
    close_radius = max(1, int(round(closing_mm / iso_mm)))
    tissue = binary_closing(tissue, ball(close_radius))
    barrier = _resize_mask(tissue, image.shape)

    seeds = _air_border_seeds(image, seed_max)
    if not np.any(seeds):
        logger.warning("No air seeds found on the image border; external air mask is empty")
        return np.zeros(image.shape, dtype=np.int16)

    ext_safe = binary_propagation(seeds & ~barrier, structure=_STRUCT6, mask=~barrier)
    below = image <= thr
    ext_leaky = binary_propagation(seeds & below, structure=_STRUCT6, mask=below)
    if boundary_band_mm > 0 and np.any(~ext_safe):
        dist_into_body = distance_transform_edt(~ext_safe, sampling=spacing)
        air = ext_leaky & (ext_safe | (dist_into_body <= boundary_band_mm))
    else:
        air = ext_safe

    # Partial-volume skin sits just above the air threshold and inverts to a
    # bright rim. Include it only when it is brighter than air (so this is not
    # cortical bone) and within a thin shell of the mask.
    rim_fraction = max(float(rim_fraction), tissue_fraction + 0.05)
    if rim_mm > 0 and np.any(air) and np.any(~air):
        rim_thr = air_level + rim_fraction * (tissue_mode - air_level)
        dist_from_air = distance_transform_edt(~air, sampling=spacing)
        shell = (~air) & (dist_from_air <= rim_mm) & (image > thr) & (image <= rim_thr)
        air = air | shell

    logger.info("External air mask covers %.1f%% of the volume", 100.0 * float(np.mean(air)))
    return air.astype(np.int16)


def mask_internal_air(image_array: np.ndarray,
                      external_air_mask: np.ndarray,
                      spacing_mm: tuple[float, float, float] | None = None,
                      opening_mm: float = 2.0,
                      min_volume_mm3: float = 40.0,
                      iso_mm: float = 1.0,
                      ) -> np.ndarray:
    """
    Mask thick internal air (sinuses, oral and pharyngeal airway).

    The threshold is taken from external air several millimetres away from
    tissue, so it stays near true air rather than the partial-volume ramp.
    An opening then drops thin dark structures, which is where cortical bone
    lives. Thick bone and teeth are protected by that low threshold: if they
    are brighter than the air core they are not candidates.

    Returns an int16 mask, 1 on internal air. External air is not included.
    """
    image = np.asarray(image_array, dtype=np.float32)
    external = np.asarray(external_air_mask) > 0
    if image.shape != external.shape:
        raise ValueError("image and external air mask shapes differ")
    if not np.any(external):
        return np.zeros(image.shape, dtype=np.int16)
    if spacing_mm is None:
        spacing = np.ones(3, dtype=np.float64)
    else:
        spacing = np.asarray(spacing_mm, dtype=np.float64)

    air_level, tissue_mode = _estimate_air_and_tissue(image)
    dist_out = distance_transform_edt(external, sampling=spacing)
    core = dist_out >= 3.0
    if int(np.count_nonzero(core)) < 1000:
        core = external
    air_hi = float(np.percentile(image[core], 99.5))
    # Stay close to measured external air. The cap keeps a noisy air estimate
    # from climbing into cortical bone, which on ZTE is the next darker tissue.
    cap = air_level + 0.12 * (tissue_mode - air_level)
    cut = min(air_hi + 0.03 * (tissue_mode - air_hi), cap)
    logger.info(
        "Internal air mask: core air p99.5=%.2f cut=%.2f (cap %.2f) opening=%.1fmm",
        air_hi, cut, cap, opening_mm,
    )

    candidate = (~external) & (image <= cut)
    if not np.any(candidate):
        return np.zeros(image.shape, dtype=np.int16)

    zoom_factors = spacing / float(iso_mm)
    small_shape = tuple(max(1, int(round(n * z))) for n, z in zip(image.shape, zoom_factors))
    small = _resize_mask(candidate, small_shape)
    open_radius = max(1, int(round(opening_mm / iso_mm)))
    small = binary_opening(small, ball(open_radius))
    min_voxels = max(10, int(round(min_volume_mm3 / (iso_mm ** 3))))
    small = remove_small_objects(small, min_size=min_voxels)
    internal = _resize_mask(small, image.shape)
    internal = internal & candidate
    logger.info("Internal air mask covers %.1f%% of the volume", 100.0 * float(np.mean(internal)))
    return internal.astype(np.int16)


def _build_air_contour(imageData: vtk.vtkImageData, airThreshold: float, n_shrink_wrap_iterations: int) -> vtk.vtkPolyData:
    """
    Build a contour of the air in the volume data.
    """
    face_contour = vtkfilters.contourFilter(imageData, airThreshold)
    face_contour = vtkfilters.getConnectedRegionLargest(face_contour) 
    initial_wrap = vtkfilters.shrinkWrapData(face_contour)
    initial_wrap = mark_planar_faces(initial_wrap)
    face_contour_closed = iterative_shrink_wrap(face_contour, wrapped_surface=initial_wrap,
                                                max_iterations=n_shrink_wrap_iterations)
    return face_contour_closed


def mark_planar_faces(shrinkwrap: vtk.vtkPolyData,
                      planar_angle_threshold_deg: float = 10.0,
                      planar_percent_threshold: float = 35.0,
                      within_bounds_rel_threshold: float = 0.1) -> vtk.vtkPolyData:
    """
    """
    n_cells = shrinkwrap.GetNumberOfCells()
    face_labels = np.zeros(n_cells, dtype=np.int32)
    face_fix = np.zeros(n_cells, dtype=np.int32)
    centroids, norms = vtkfilters.getPolyDataCenterPtNormal(shrinkwrap)
    cp = np.array(shrinkwrap.GetCenter())
    bounds = shrinkwrap.GetBounds()
    sides = {1: [0, [-1,0,0]],
             2: [0, [1,0,0]],
             3: [1, [0,-1,0]],
             4: [1, [0,1,0]],
             5: [2, [0,0,-1]],
             6: [2, [0,0,1]]
             }
    bounds_pts = [cp for _ in range(6)]
    for i in range(6):
        bounds_pts[i][sides[i+1][0]] = bounds[i]
    max_bound = max([bounds[1]-bounds[0], bounds[3]-bounds[2], bounds[5]-bounds[4]])
    plane_dist_thresh = within_bounds_rel_threshold * max_bound
    logger.debug(f"Shrinkwrap: Maximum bound = {max_bound}. Plane distance threshold = {plane_dist_thresh:0.1f}")

    side_counts = {0:0, 1:0, 2:0, 3:0, 4:0, 5:0, 6:0}
    for k1 in range(n_cells):
        for k2 in range(6):
            angle = vtkfilters.ftk.angleBetween2Vec(norms[k1], sides[k2+1][1], RETURN_DEGREES=True)
            plane_dist = vtkfilters.ftk.distanceToPlane(centroids[k1], sides[k2+1][1], bounds_pts[k2])
            if plane_dist < plane_dist_thresh: # Close to "boundary"
                if angle < 30: # Face normal is general orthogonal direction
                    side_counts[k2+1] += 1
                if angle < planar_angle_threshold_deg: # Face normal is true orthogonal direction
                    face_labels[k1] = k2+1
    logger.debug(f"Total faces on each side: {side_counts}")
    for k1 in side_counts.keys():
        if k1 == 0:
            continue
        side_counts[k1] = int(np.sum(face_labels==k1) / float(side_counts[k1]) * 100.0)
    logger.debug(f"Percent planar faces on each side: {side_counts}")
    for k1 in range(n_cells):
        if side_counts[face_labels[k1]] > planar_percent_threshold:
            face_fix[k1] = 1.0
    vtkfilters.addNpArray(shrinkwrap, face_labels, "Planar", pointData=False)
    vtkfilters.addNpArray(shrinkwrap, face_fix, "FIXED", pointData=False)
    shrinkwrap = vtkfilters.cellToPointData(shrinkwrap)
    return shrinkwrap


def _subdivide(polydata, nSubdivisions: int = 2):
    filter = vtk.vtkLinearSubdivisionFilter()
    filter.SetInputData(polydata)
    filter.SetNumberOfSubdivisions(nSubdivisions)
    filter.Update()
    return filter.GetOutput()


def iterative_shrink_wrap(target_surface: vtk.vtkPolyData,
                            wrapped_surface: vtk.vtkPolyData,
                            max_iterations: int = 5,
                            fixed_point_threshold: float = 0.3 ):
    
    c0 = 0
    for c0 in range(max_iterations):
        c0 += 1
        wrapped_surface = _subdivide(wrapped_surface, 1)
        pts_orig = vtkfilters.getPtsAsNumpy(wrapped_surface)
        logger.debug(f"Iterative shrink wrap, iteration {c0}, number of points {len(pts_orig)}")
        pts_fixed = vtkfilters.getArrayAsNumpy(wrapped_surface, "FIXED") > fixed_point_threshold
        wrapped_surface = vtkfilters.shrinkWrapData(target_surface, wrapped_surface)
        for k1 in range(wrapped_surface.GetNumberOfPoints()):
            if pts_fixed[k1]:
                wrapped_surface.GetPoints().SetPoint(k1, pts_orig[k1])
    else:
        logger.warning(f"iterative_shrink_wrap reached {max_iterations} max_iterations without full convergence.")
    return wrapped_surface



def _get_air_threshold_from_slices(Array3D: np.ndarray) -> float:
    """
    Identify the threshold value for air

    """
    # dims = Array3D.shape
    # thresholds = [threshold_otsu(Array3D[i, :, :]) for i in range(dims[0])]
    # return np.median(thresholds)
    walls = {
        0: Array3D[0, :, :],
        2: Array3D[-1, :, :],
        1: Array3D[:, 0, :],
        3: Array3D[:, -1, :],
        4: Array3D[:, :, 0],
        5: Array3D[:, :, -1],
    }
    Awalls = np.hstack([walls[iFace].flatten() for iFace in range(6)])
    threshold = threshold_otsu(Awalls)
    # print(f"Threshold: {threshold}")
    # faces_air = {iFace: bool(np.percentile(walls[iFace], 99) < threshold) for iFace in range(6)}
    # Awalls_air = np.hstack([walls[iFace].flatten() for iFace in range(6) if faces_air[iFace]])
    return threshold


def denoise3DA(A3D, alpha, patch_size, patch_distance):
    """
    Non-local means denoising of a 3D array.

    Args:
        A3D: 3D numpy array.
        alpha: alpha parameter for the non-local means denoising.
        patch_size: patch size for the non-local means denoising.
        patch_distance: patch distance for the non-local means denoising.

    Returns:
        dnA: 3D numpy array containing the denoised data.
    """
    dnA = np.zeros(A3D.shape)
    for k1 in range(A3D.shape[2]):
        iA = img_as_float(A3D[:,:,k1])
        sigmaEst = np.mean(estimate_sigma(iA))
        dnA[:,:,k1] = denoise_nl_means(iA, h=alpha*sigmaEst, patch_size=patch_size, patch_distance=patch_distance)
    return dnA



def keep_components_touching_side_faces(mask: np.ndarray) -> np.ndarray:
    """
    Keep only connected mask components that touch side faces 1-4.

    Assumes volume axis order is (z, y, x):
    - face 1/2: x=0 and x=-1
    - face 3/4: y=0 and y=-1
    - face 5/6 (excluded): z=0 and z=-1

    Returns:
        np.ndarray: 3D numpy array containing the mask.
    """
    if mask.size == 0:
        return mask

    labels = label(mask, connectivity=1)
    # print(f"Number of components: {labels.max()}, {labels.shape}")
    # for iLabel in range(1, labels.max() + 1):
    #     print(f"Component {iLabel} size: {np.sum(labels == iLabel)}")
    # return labels
    if labels.max() == 0:
        return mask
    touching_labels = np.unique(
        np.concatenate(
            [
                labels[0, :, :].ravel(),   # x-min
                labels[-1, :, :].ravel(),  # x-max
                labels[:, 0, :].ravel(),   # y-min
                labels[:, -1, :].ravel(),  # y-max
            ]
        )
    )
    touching_labels = touching_labels[touching_labels != 0]
    if touching_labels.size == 0:
        return np.zeros_like(mask, dtype=bool)

    return np.isin(labels, touching_labels).astype(np.int16)


def scaleImageData(imageData, scaleFactor):
    res = imageData.GetSpacing()
    oo = imageData.GetOrigin()
    imageData.SetSpacing([i*scaleFactor for i in res])
    imageData.SetOrigin([i*scaleFactor for i in oo])
    return imageData

# =========================================================================================
# Mask edge smoothin
# =========================================================================================

def _gaussianSmooth(imageData, standardDeviation, radiusFactor):
    gaussian = vtkfilters.vtk.vtkImageGaussianSmooth()
    gaussian.SetDimensionality(3)
    gaussian.SetInputData(imageData)
    gaussian.SetStandardDeviations(standardDeviation, standardDeviation, standardDeviation)
    gaussian.SetRadiusFactors(radiusFactor, radiusFactor, radiusFactor)
    gaussian.Update()
    return gaussian.GetOutput()


def _get_edge_mask(mask_array, nErode_iter):
    bw = (mask_array > 0.5).astype(int)
    bw_e = binary_erosion(bw, ball(nErode_iter))
    # if nErode_iter > 1:
    #     for _ in range(nErode_iter):
    #         bw_e = binary_erosion(bw_e)
    edge_bw = np.logical_and(bw, ~bw_e)
    return edge_bw


def smooth_at_mask_edge(AImage, Amask, n_iterations):
    """Feather the tissue side of an air mask down toward zero.

    The previous filter wrote the local maximum onto the boundary, which left
    a bright halo after inversion. This blend uses a blur that already has air
    set to zero, and only inside a band of tissue next to the mask. Voxels
    deeper than ``n_iterations`` are unchanged. Air voxels stay zero.
    """
    if n_iterations is None or n_iterations <= 0:
        return AImage
    air = np.asarray(Amask) > 0.5
    if not np.any(air) or not np.any(~air):
        out = np.array(AImage, copy=True)
        out[air] = 0
        return out

    original_dtype = np.asarray(AImage).dtype
    image = np.array(AImage, dtype=np.float32, copy=True)
    image[air] = 0
    sigma = max(0.8, float(n_iterations) / 2.0)
    blurred = gaussian_filter(image, sigma=sigma)
    dist = distance_transform_edt(~air)
    band = (~air) & (dist <= n_iterations)
    # 0 on the air boundary (use the darkened blur), 1 at the inner edge of the band.
    weight = np.clip(dist / float(n_iterations), 0.0, 1.0).astype(np.float32)
    image[band] = weight[band] * image[band] + (1.0 - weight[band]) * blurred[band]
    image[air] = 0
    if np.issubdtype(original_dtype, np.integer):
        info = np.iinfo(original_dtype)
        image = np.clip(np.rint(image), info.min, info.max).astype(original_dtype)
    return image

    





# =========================================================================================
# Bias field correction
# =========================================================================================
def sitk_image_fromArray(arr3D: np.ndarray, origin: tuple[float, float, float], spacing: tuple[float, float, float]) -> sitk.Image:
    """
    Create a SimpleITK image from a 3D numpy array.

    Args:
        arr3D: 3D numpy array.
        origin: origin of the image.
        spacing: spacing of the image.
    """
    img_sitk = sitk.GetImageFromArray(arr3D)
    img_sitk.SetOrigin(origin)
    img_sitk.SetSpacing(spacing)
    return img_sitk

def sitkHelper_VTKToITKImage(imgVTK, arrayName=None):
    if arrayName is not None:
        imgA = vtkfilters.getArrayAsNumpy(imgVTK, arrayName)
    else:
        imgA = vtkfilters.getScalarsAsNumpy(imgVTK)
    dims = list(imgVTK.GetDimensions())
    if np.ndim(imgA) > 1:
        imgA = np.reshape(imgA, dims+[3], 'F')
        imgA = np.transpose(imgA, (2, 1, 0, 3))
    else:
        imgA = np.reshape(imgA, imgVTK.GetDimensions(), 'F')
        imgA = np.transpose(imgA, (2, 1, 0))

    oo = imgVTK.GetPoint(0)
    imgSITK = sitk_image_fromArray(imgA, oo, imgVTK.GetSpacing())
    imgSITK_ = sitk.Cast(imgSITK, sitk.sitkFloat32)
    return imgSITK_

def sitkHelper_ITKToVTKImage(imObj: sitk.Image, arrayName: str = 'PixelData') -> vtk.vtkImageData:
    """

    Args:
        imObj: SimpleITK image object.
        arrayName: name of the array to set in the vtkImageData object. Default is 'PixelData'.

    Returns:
        vtkImageData object.
    """
    ii = vtk.vtkImageData()
    ii.SetSpacing(imObj.GetSpacing())
    ii.SetOrigin(imObj.GetOrigin())
    k,j,i = imObj.GetSize()
    ii.SetDimensions([k,j,i])
    arr = sitk.GetArrayFromImage(imObj)
    if np.ndim(arr) == 4:
        arr = np.transpose(arr, (2, 1, 0, 3))
        arr = np.reshape(arr, (np.prod(arr.shape[:3]), arr.shape[-1]), 'F')
    else:
        arr = np.transpose(arr, (2, 1, 0))
        arr = np.ndarray.flatten(arr, 'F')
    vtkfilters.addNpArray(ii, arr, arrayName, SET_SCALAR=True)
    return ii




def bias_correct_3d(image, sigma=(30, 30, 30), iterations=5, epsilon=1e-6, tissue_percentiles=(10, 90), mask=None):
    """
    3D multiplicative bias-field correction.

    Parameters
    ----------
    image : ndarray
        3D image, expected to have positive intensities.
    sigma : tuple of floats
        Gaussian smoothing scale, in voxels.
        Should be substantially larger than anatomical structures.
    iterations : int
        Number of correction iterations.
    epsilon : float
        Numerical stability.
    tissue_percentiles : tuple
        Initial percentile range used to identify tissue.
    mask : ndarray, optional
        Optional foreground mask.

    Returns
    -------
    corrected : ndarray
        Bias-corrected image.
    bias_field : ndarray
        Estimated multiplicative bias field.
    tissue_mask : ndarray
        Final tissue mask.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 3:
        raise ValueError("Input must be a 3D image")
    if np.any(image < 0):
        raise ValueError("Image must have non-negative intensities")
    # Initial foreground mask
    if mask is None:
        foreground = image > 0
    else:
        foreground = np.asarray(mask, dtype=bool) & (image > 0)
    if not np.any(foreground):
        raise ValueError("No foreground voxels")

    # Initial tissue intensity range
    values = image[foreground]
    low, high = np.percentile(values, tissue_percentiles)
    tissue = (foreground & (image >= low) & (image <= high))
    log_image = np.log(np.maximum(image, epsilon))
    log_bias = np.zeros_like(log_image)
    for _ in range(iterations):
        # Estimate smooth bias field using normalised convolution
        numerator = gaussian_filter(tissue.astype(float) * (log_image - log_bias), sigma=sigma)
        denominator = gaussian_filter(tissue.astype(float), sigma=sigma)
        estimate = numerator / np.maximum(denominator, epsilon)
        # Update bias estimate
        log_bias += estimate
        # Remove arbitrary global offset
        offset = np.median(log_bias[tissue])
        log_bias -= offset
        # Update corrected image
        corrected_log = log_image - log_bias
        # Update tissue mask using corrected intensities
        tissue_values = corrected_log[foreground]
        low, high = np.percentile(tissue_values, tissue_percentiles)
        tissue = (foreground & (corrected_log >= low) & (corrected_log <= high))

    bias_field = np.exp(log_bias)
    corrected = image / bias_field
    return corrected, bias_field, tissue


def biasFieldCorrection(imageData: vtk.vtkImageData, arrayName: str, numberFittingLevels: int = 4,
                        maxIterations: int = 50, shrinkFactor: int | list[int] | None = None, maskImage: vtk.vtkImageData | None = None) -> vtk.vtkImageData:
    """
    Bias field correction using SimpleITK.

    Args:
        imageData: vtkImageData object containing the volume data.
        arrayName: name of the array containing the volume data.
        numberFittingLevels: number of fitting levels. Default is 4.
        maxIterations: maximum number of iterations. Default is 50.
        shrinkFactor: shrink factor. Default is None.
        maskImage: vtkImageData object containing the mask. Default is None.
        arrayNameOut: name of the array to set in the vtkImageData object. Default is None.

    Returns:
        vtkImageData object containing the bias field corrected volume data.
    """
    inputImage = sitkHelper_VTKToITKImage(imageData, arrayName=arrayName)
    image = inputImage
    if shrinkFactor is not None:
        if not type(shrinkFactor) == list:
            shrinkFactor = [shrinkFactor]
        shrinkFactor = shrinkFactor * inputImage.GetDimension()
        image = sitk.Shrink(inputImage, shrinkFactor)
        if maskImage is not None:
            maskImage = sitk.Shrink(maskImage, shrinkFactor)

    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([maxIterations] * numberFittingLevels)
    ## 
    corrector.SetBiasFieldFullWidthAtHalfMaximum(0.1)
    corrector.SetConvergenceThreshold(1e-5)
    corrector.SetWienerFilterNoise(0.01)
    corrector.SetNumberOfHistogramBins(128)
    corrector.SetSplineOrder(3)
    ##
    if maskImage is not None:
        output = corrector.Execute(image, maskImage)
    else:
        output = corrector.Execute(image)
    log_bias_field = corrector.GetLogBiasFieldAsImage(inputImage)
    output = inputImage / sitk.Exp( log_bias_field )            
    output = sitk.RescaleIntensity(output)
    output = sitk.Cast(output, sitk.sitkUInt16)
    return sitkHelper_ITKToVTKImage(output, arrayName=arrayName)


# =========================================================================================
# SIGNAL INVERSION
# =========================================================================================
def contrastStretch_percentile(array: np.ndarray,
                               pmin: float = 5,
                               pmax: float = 99,
                               air_mask: np.ndarray | None = None,
                               tissue_percentile: float = 75,
                               tissue_out: tuple[float, float] = (700, 2400),
                               bone_out: float = 8000,
                               ) -> np.ndarray:
    """
    Map an inverted ZTE volume into a CT-like gray scale.

    Soft tissue is a narrow cluster of low inverted values. A single linear
    stretch from that cluster up to bone crushes tissue into a few gray levels.
    This mapping gives the soft-tissue percentiles their own output range, then
    sends the darker tail (bone) up to ``bone_out``.

    Percentiles are computed on non-air voxels when ``air_mask`` is given, so
    residual air does not set the top of the scale. Air is not zeroed here.
    """
    values = np.asarray(array, dtype=np.float64)
    if air_mask is None:
        sample = values[values > 1e-5]
    else:
        sample = values[np.asarray(air_mask) <= 0]
    if sample.size < 100:
        sample = values.ravel()
    tissue_percentile = float(np.clip(tissue_percentile, pmin + 1, pmax - 0.1))
    p_tissue_lo, p_tissue_hi, p_bone = np.percentile(
        sample, (pmin, tissue_percentile, pmax)
    )
    if p_bone <= p_tissue_lo:
        raise ValueError("Contrast stretch percentiles are degenerate")

    tissue_lo, tissue_hi = tissue_out
    out = np.empty(values.shape, dtype=np.float64)
    tissue = values <= p_tissue_hi
    span_t = max(p_tissue_hi - p_tissue_lo, 1e-6)
    out[tissue] = tissue_lo + np.clip((values[tissue] - p_tissue_lo) / span_t, 0.0, 1.0) * (tissue_hi - tissue_lo)
    span_b = max(p_bone - p_tissue_hi, 1e-6)
    out[~tissue] = tissue_hi + np.clip((values[~tissue] - p_tissue_hi) / span_b, 0.0, 1.0) * (bone_out - tissue_hi)
    logger.info(
        "Contrast stretch: tissue %.1f–%.1f → %.0f–%.0f, bone percentile → %.0f",
        p_tissue_lo, p_tissue_hi, tissue_lo, tissue_hi, bone_out,
    )
    return np.clip(np.rint(out), -32768, 32767).astype(np.int16)



def signalLogInverse(array: np.ndarray) -> np.ndarray:
    A_plus1 = array + 1.0
    AI = -1.0 * np.log(A_plus1)
    AI = AI + np.abs(np.min(AI))
    return AI

