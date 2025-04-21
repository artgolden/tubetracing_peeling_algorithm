import open3d as o3d
import numpy as np

import tifffile as tiff
import numpy as np
voxels = tiff.imread("/scratch/artemiy/test_data_for_serosa_peeling/peeling_debug/filtering_dirt_outliers_in_mask_after_wbns/tp_704_wbns_surface_voxels_true.tif")
points_np = np.argwhere(voxels)

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points_np)


# Apply Statistical Outlier Removal
# cl, ind = pcd.remove_statistical_outlier(nb_neighbors=40, std_ratio=1.0)
cl, ind = pcd.remove_radius_outlier(nb_points=10, radius=8)

# Extract inliers and outliers
inlier_cloud = pcd.select_by_index(ind)
outlier_cloud = pcd.select_by_index(ind, invert=True)

# Visualize
inlier_cloud.paint_uniform_color([0, 1, 0])  # Green for inliers
outlier_cloud.paint_uniform_color([1, 0, 0])  # Red for outliers
o3d.visualization.draw_geometries([inlier_cloud, outlier_cloud])