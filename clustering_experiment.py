import os
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d
from sklearn.cluster import KMeans, DBSCAN


# ==========================================
# 1. 图像数据聚类模块
# ==========================================

def image_kmeans(image_path, k=5):
    """使用 K-Means 对图像进行颜色量化/分割"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图像，请检查路径: {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pixel_values = img.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)

    print(f"正在运行图像 K-Means (K={k})...")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(pixel_values)

    centers = np.uint8(kmeans.cluster_centers_)
    segmented_data = centers[labels.flatten()]
    segmented_image = segmented_data.reshape((img.shape))

    return img, segmented_image


def image_dbscan(image_path, eps=3.5, min_samples=50):
    """使用 DBSCAN 对图像进行局部/降采样分割"""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # DBSCAN 极其耗时，强制进行降采样
    scale_percent = 20  # 缩小到原来的 20%
    width = int(img.shape[1] * scale_percent / 100)
    height = int(img.shape[0] * scale_percent / 100)
    small_img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)

    pixel_values = small_img.reshape((-1, 3))

    print(f"正在运行图像 DBSCAN (eps={eps}, min_samples={min_samples})...")
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(pixel_values)

    unique_labels = np.unique(labels)
    colors = np.random.randint(0, 255, size=(len(unique_labels), 3))

    segmented_image = np.zeros_like(pixel_values, dtype=np.uint8)
    for i, label in enumerate(labels):
        if label == -1:
            segmented_image[i] = [0, 0, 0]  # 噪声为黑色
        else:
            segmented_image[i] = colors[label % len(colors)]

    segmented_image = segmented_image.reshape((small_img.shape))
    return small_img, segmented_image


# ==========================================
# 2. 点云数据聚类模块
# ==========================================

def load_point_cloud_from_file(file_path):
    """从文件加载点云"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到文件: {file_path}")

    print(f"正在加载点云文件: {file_path}...")
    pcd = o3d.io.read_point_cloud(file_path)

    if pcd.is_empty():
        raise ValueError("点云为空或读取失败，请检查文件格式。")

    print(f"成功加载点云，包含 {len(pcd.points)} 个点。")
    return pcd


def generate_synthetic_point_cloud():
    """生成带有噪声的两个不规则点云团以供测试"""
    cluster1 = np.random.normal(loc=[0, 0, 0], scale=0.5, size=(1000, 3))
    cluster2 = np.random.normal(loc=[3, 0, 0], scale=[0.2, 1.5, 0.2], size=(800, 3))
    noise = np.random.uniform(low=[-2, -3, -2], high=[5, 3, 2], size=(200, 3))

    points = np.vstack((cluster1, cluster2, noise))
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    return pcd


def pointcloud_kmeans(pcd, k=2):
    """对点云进行 K-Means 聚类"""
    print(f"正在运行点云 K-Means (K={k})...")
    points = np.asarray(pcd.points)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(points)

    colors = plt.get_cmap("tab10")(labels / (k if k > 0 else 1))
    pcd_kmeans = o3d.geometry.PointCloud()
    pcd_kmeans.points = pcd.points
    pcd_kmeans.colors = o3d.utility.Vector3dVector(colors[:, :3])

    return pcd_kmeans


def pointcloud_dbscan(pcd, eps=0.35, min_points=10):
    """使用 Open3D 内置的 DBSCAN 对点云进行聚类"""
    print(f"正在运行点云 DBSCAN (eps={eps}, min_points={min_points})...")

    # 如果点云过大，建议在此处添加 pcd = pcd.voxel_down_sample(voxel_size=...)
    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
    max_label = labels.max()
    print(f"-> DBSCAN 发现了 {max_label + 1} 个簇，外加离群噪声点。")

    colors = plt.get_cmap("tab20")(labels / (max_label if max_label > 0 else 1))
    colors[labels < 0] = 0  # 噪声置黑

    pcd_dbscan = o3d.geometry.PointCloud()
    pcd_dbscan.points = pcd.points
    pcd_dbscan.colors = o3d.utility.Vector3dVector(colors[:, :3])

    return pcd_dbscan


# ==========================================
# 3. 主函数与参数解析
# ==========================================

if __name__ == "__main__":
    # 配置命令行参数
    parser = argparse.ArgumentParser(description="基于 K-Means 和 DBSCAN 的图像与点云聚类实验")
    parser.add_argument("-i", "--image", type=str, default="", help="输入图像的路径")
    parser.add_argument("-p", "--pcd", type=str, default="", help="输入点云文件的路径 (支持 .pcd, .ply 等)")
    parser.add_argument("-t", "--task", type=str, choices=['image', 'pointcloud', 'all'], default='all',
                        help="选择要运行的任务")

    args = parser.parse_args()

    print("=" * 50)
    print("聚类算法对比实验：K-Means vs DBSCAN")
    print("=" * 50)

    # -----------------------
    # 执行图像聚类任务
    # -----------------------
    if args.task in ['image', 'all']:
        print("\n>>> 开始图像聚类实验 <<<")
        image_path = args.image
        if not image_path:
            image_path = input("请输入要处理的图像路径 (直接回车跳过): ").strip()

        if image_path:
            if not os.path.exists(image_path):
                print(f"❌ 错误: 找不到文件 '{image_path}'。")
            else:
                try:
                    orig_img, kmeans_img = image_kmeans(image_path, k=5)
                    small_img, dbscan_img = image_dbscan(image_path, eps=3.5, min_samples=50)

                    plt.figure(figsize=(12, 8))
                    plt.subplot(2, 2, 1);
                    plt.imshow(orig_img);
                    plt.title("Original Image")
                    plt.subplot(2, 2, 2);
                    plt.imshow(kmeans_img);
                    plt.title("K-Means (K=5)")
                    plt.subplot(2, 2, 3);
                    plt.imshow(small_img);
                    plt.title("Downsampled for DBSCAN")
                    plt.subplot(2, 2, 4);
                    plt.imshow(dbscan_img);
                    plt.title("DBSCAN (Black = Noise)")
                    plt.tight_layout();
                    plt.show()
                except Exception as e:
                    print(f"❌ 图像处理失败: {e}")

    # -----------------------
    # 执行点云聚类任务
    # -----------------------
    if args.task in ['pointcloud', 'all']:
        print("\n>>> 开始点云聚类实验 <<<")
        try:
            # 判断是否从文件加载
            if args.pcd:
                pcd = load_point_cloud_from_file(args.pcd)
            else:
                print("未提供点云文件，将生成合成点云进行演示...")
                pcd = generate_synthetic_point_cloud()

            pcd.paint_uniform_color([0.6, 0.6, 0.6])

            print("1/3. 展示原始点云 (关闭窗口以继续)...")
            o3d.visualization.draw_geometries([pcd], window_name="Original Point Cloud")

            pcd_kmeans = pointcloud_kmeans(pcd, k=2)
            print("2/3. 展示 K-Means 结果 (关闭窗口以继续)...")
            o3d.visualization.draw_geometries([pcd_kmeans], window_name="K-Means Clustering")

            pcd_dbscan = pointcloud_dbscan(pcd, eps=0.35, min_points=10)
            print("3/3. 展示 DBSCAN 结果 (关闭窗口以结束)...")
            o3d.visualization.draw_geometries([pcd_dbscan], window_name="DBSCAN Clustering")

            print("✅ 点云实验完成！")
        except Exception as e:
            print(f"❌ 点云处理失败: {e}")

    print("\n🎉 实验全部运行完毕！")