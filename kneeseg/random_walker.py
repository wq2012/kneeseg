import numpy as np
from skimage.segmentation import random_walker

def solve_random_walker(image, labels, beta=130, mode='cg_mg'):
    """
    Refines a segmentation using the Random Walker algorithm.
    
    Args:
        image: 3D numpy array (grayscale image).
        labels: 3D numpy array where:
            0: unlabeled voxels
            1, 2, ...: seed voxels for different classes
        beta: Weighting parameter for the Gaussian edge weight function.
        mode: Solver mode ('cg', 'cg_mg', 'bf').
        
    Returns:
        Refined label map.
    """
    # Normalize image to [0, 1] if not already
    img_min, img_max = image.min(), image.max()
    if img_max > img_min:
        img_norm = (image - img_min) / (img_max - img_min)
    else:
        img_norm = image
        
    # Run random walker
    # Note: Skimage's RW is very robust.
    # spacing can be provided for anisotropic data
    
    # IMPORTANT: RW might remap labels if they are not contiguous.
    # We must handle the mapping manually to be safe.
    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels > 0]
    
    if len(unique_labels) == 0:
        return labels # No seeds, nothing to do
        
    # Map to 1..K
    mapping = {label: i+1 for i, label in enumerate(unique_labels)}
    inverse_mapping = {i+1: label for i, label in enumerate(unique_labels)}
    
    mapped_labels = np.zeros_like(labels)
    for label, mapped_val in mapping.items():
        mapped_labels[labels == label] = mapped_val
        
    refined_mapped = random_walker(img_norm, mapped_labels, beta=beta, mode=mode)
    
    # Map back
    refined_labels = np.zeros_like(refined_mapped)
    for mapped_val, label in inverse_mapping.items():
        refined_labels[refined_mapped == mapped_val] = label
        
    return refined_labels

def cart_refinement_with_priors(image, prob_maps, masks=None, beta=130):
    """
    Refines cartilage probabilities using Random Walker with high-confidence RF seeds.

    Args:
        image: 3D numpy array (grayscale image).
        prob_maps: 4D array of shape (C, Z, Y, X) where channel 0 is background.
        masks: Optional dict of 3D binary bone masks (voxels inside bone masks are
            excluded from cartilage foreground seeds).
        beta: Random Walker edge weight parameter.
    """
    seeds = np.zeros(image.shape, dtype=int)
    bone_union = np.zeros(image.shape, dtype=bool)
    if masks:
        for b_mask in masks.values():
            if b_mask is not None:
                bone_union |= (b_mask > 0)
    if prob_maps.shape[0] > 0:
        seeds[prob_maps[0] > 0.9] = 1
    for i in range(1, prob_maps.shape[0]):
        fg_seed = (prob_maps[i] > 0.9) & (~bone_union)
        seeds[fg_seed] = i + 1
    if not np.any(seeds > 1):
        return np.zeros(image.shape, dtype=np.uint8)
    refined = solve_random_walker(image, seeds, beta=beta)
    out = np.where(refined > 1, refined - 1, 0).astype(np.uint8)
    if np.any(bone_union):
        out[bone_union] = 0
    return out
