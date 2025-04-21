import open3d as o3d
import numpy as np

# Load or generate a sample point cloud (here, a noisy sphere)
mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0)
mesh.compute_vertex_normals()
pcd = mesh.sample_points_poisson_disk(number_of_points=1000)

# Add synthetic noise
noise = np.random.normal(scale=0.02, size=np.asarray(pcd.points).shape)
pcd.points = o3d.utility.Vector3dVector(np.asarray(pcd.points) + noise)

# Apply Statistical Outlier Removal
cl, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

# Extract inliers and outliers
inlier_cloud = pcd.select_by_index(ind)
outlier_cloud = pcd.select_by_index(ind, invert=True)

# Visualize
inlier_cloud.paint_uniform_color([0, 1, 0])  # Green for inliers
outlier_cloud.paint_uniform_color([1, 0, 0])  # Red for outliers
o3d.visualization.draw_geometries([inlier_cloud, outlier_cloud])