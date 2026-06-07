"""
基于 SVM 的人脸识别图像分类
按照四大步骤重构：1.展示与分析 2.预处理 3.SVM分类 4.结果评价
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn import metrics
import seaborn as sns

def main():
    print("="*60)
    print("步骤 1：数据集下载、展示与分析")
    print("="*60)

    # 将数据下载到当前目录下的 olivetti_data 文件夹
    current_dir = os.getcwd()
    data_path = os.path.join(current_dir, "olivetti_data")
    if not os.path.exists(data_path):
        os.makedirs(data_path)

    print(f"正在加载数据集 (路径: {data_path})...")
    faces = fetch_olivetti_faces(data_home=data_path, shuffle=True, random_state=42)

    X = faces.data
    y = faces.target

    print(f"【数据集分析】")
    print(f"总样本数: {X.shape[0]} 张图片")
    print(f"每张图特征数: {X.shape[1]} 维 (64x64像素)")
    print(f"类别数: {len(np.unique(y))} 个人")

    print("\n正在展示前 10 张图片...")
    _, axes = plt.subplots(nrows=2, ncols=5, figsize=(12, 5), subplot_kw={'xticks': [], 'yticks': []})
    for ax, image, label in zip(axes.flat, faces.images, y):
        ax.imshow(image, cmap=plt.cm.gray)
        ax.set_title(f"Person ID: {label}")
    plt.suptitle("Step 1: Dataset Visualization", fontsize=16)
    plt.show()


    print("\n" + "="*60)
    print("步骤 2：数据预处理探讨与执行")
    print("="*60)

    print("【探讨 1：是否需要归一化？】")
    print(f"当前数据的最大像素值: {np.max(X):.2f}")
    print(f"当前数据的最小像素值: {np.min(X):.2f}")
    print("结论：数据已经在 0.0 到 1.0 之间，无需进行额外的归一化(Normalization)。")

    print("\n【探讨 2：是否需要展平？】")
    print(f"当前 X 的形状为 {X.shape}，已经是 1D 向量。")
    print("结论：scikit-learn 已将其从 2D 矩阵展平，无需再次展平(Flatten)。")

    print("\n【执行预处理：数据集划分】")
    # 划分训练集和测试集 (70% 训练, 30% 测试)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    print(f"划分完毕！训练集包含 {X_train.shape[0]} 个样本，测试集包含 {X_test.shape[0]} 个样本。")


    print("\n" + "="*60)
    print("步骤 3：SVM 分类")
    print("="*60)

    # 构建 SVM 分类器
    # 使用 RBF 核函数处理非线性图像数据，class_weight='balanced' 应对潜在的样本不平衡
    print("正在构建并训练 SVM 分类器 (Kernel: RBF)...")
    classifier = SVC(kernel='rbf', gamma='scale', C=1.0, class_weight='balanced')

    # 开始训练
    classifier.fit(X_train, y_train)
    print("SVM 模型训练完成！")


    print("\n" + "="*60)
    print("步骤 4：结果评价")
    print("="*60)

    # 使用测试集进行预测
    print("正在对测试集进行预测...")
    predicted = classifier.predict(X_test)

    # 4.1 定量评价：计算准确率和分类报告
    accuracy = metrics.accuracy_score(y_test, predicted)
    print(f"\n【定量评价】 模型在测试集上的总体准确率 (Accuracy): {accuracy * 100:.2f}%\n")
    print("详细分类报告 (Precision, Recall, F1-score):")
    print(metrics.classification_report(y_test, predicted, zero_division=0))

    # 4.2 定性评价：绘制混淆矩阵热力图
    print("\n【定性评价 1】 正在生成混淆矩阵热力图...")
    conf_matrix = metrics.confusion_matrix(y_test, predicted)
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=False, cmap="Blues", cbar=True)
    plt.title("Step 4: Confusion Matrix Heatmap", fontsize=14)
    plt.xlabel("Predicted Person ID")
    plt.ylabel("True Person ID")
    plt.show()

    # 4.3 定性评价：可视化预测错误的样本
    print("\n【定性评价 2】 正在提取并展示错误分类的样本进行分析...")
    misclassified_indices = np.where(y_test != predicted)[0]
    n_mis = len(misclassified_indices)

    print(f"测试集中共有 {n_mis} 张图片被错误分类。")

    if n_mis > 0:
        n_show = min(10, n_mis) # 最多显示 10 张错误图片
        fig, axes = plt.subplots(nrows=2, ncols=5, figsize=(15, 6),
                               subplot_kw={'xticks': [], 'yticks': []})

        axes_flat = axes.flatten()
        for i in range(n_show):
            idx = misclassified_indices[i]
            ax = axes_flat[i]
            # 还原为 64x64 图像以供显示
            image_data = X_test[idx].reshape(64, 64)
            ax.imshow(image_data, cmap=plt.cm.gray)
            ax.set_title(f"True: {y_test[idx]}\nPred: {predicted[idx]}", color='red')

        for j in range(n_show, len(axes_flat)):
            axes_flat[j].axis('off')

        fig.suptitle(f"Step 4: Misclassified Analysis (Showing {n_show} of {n_mis})", color='red', fontsize=16)
        plt.show()
    else:
        print("完美！所有测试图片都被正确分类。")

if __name__ == "__main__":
    main()