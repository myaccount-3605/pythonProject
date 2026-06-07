import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
import warnings

# 忽略无关的警告信息
warnings.filterwarnings('ignore')

# 设置 matplotlib 中文字体，防止图表标题乱码
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


def run_step_by_step_experiment_with_eda():
    print("=" * 65)
    print("🚀 树模型全家族综合实验 (含 EDA 数据展示 + 无循环展开版)")
    print("=" * 65)

    # ==========================================
    # 模块 1: 数据加载与预处理
    # ==========================================
    print("\n[1/5] 正在加载 Digits 手写数字数据集...")
    digits = load_digits()
    X = digits.data
    y = digits.target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"✅ 数据加载完成！总样本数: {X.shape[0]}，特征维度: {X.shape[1]} (64像素)")
    print(f"   训练集: {X_train.shape[0]} 条 | 测试集: {X_test.shape[0]} 条\n")

    # ==========================================
    # 模块 2: 数据探索与可视化 (EDA)
    # ==========================================
    print("[2/5] 正在进行数据探索与可视化 (EDA)...")

    # 2.1 抽取 4 个样本
    fig_samples, axes_samples = plt.subplots(nrows=1, ncols=4, figsize=(10, 3))
    for ax, image, label in zip(axes_samples, digits.images, digits.target):
        ax.set_axis_off()
        ax.imshow(image, cmap=plt.cm.gray_r, interpolation='nearest')
        ax.set_title(f'真实标签: {label}')
    plt.suptitle("图1：Digits 数据集样本展示 (8x8 像素)", fontsize=14)
    plt.savefig("01_digits_samples.png", dpi=150)
    print("  -> 样本图片已保存: '01_digits_samples.png'")

    # 2.2 PCA 降维投影
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap=plt.cm.get_cmap('tab10', 10), alpha=0.7,
                          edgecolors='none')
    cbar = plt.colorbar(scatter, ticks=range(10))
    cbar.set_label('手写数字真实标签 (0-9)', fontsize=12)

    plt.title("图2：Digits 数据集 PCA 二维降维投影\n(观察多分类数据在空间中的重叠与纠缠情况)", fontsize=16, pad=15)
    plt.xlabel("第一主成分 (PC 1)", fontsize=12)
    plt.ylabel("第二主成分 (PC 2)", fontsize=12)

    plt.text(X_pca[:, 0].min(), X_pca[:, 1].max() - 5,
             "痛点分析：数字边界严重重叠（如数字3, 9, 5）。\n单棵决策树的直线切分极易过拟合，急需集成学习拯救！",
             fontsize=11, bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray'))

    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig("02_digits_pca.png", dpi=300)
    print("  -> 数据分布散点图已保存: '02_digits_pca.png'\n")

    # ==========================================
    # 模块 3: 模型逐一训练与全维度指标评估 (完全展开，无循环)
    # ==========================================
    print("[3/5] 开始逐一训练各个模型...\n")
    print("-" * 85)
    print(f"{'模型名称':<25} | {'准确率(Acc)':<10} | {'精确率(Pre)':<10} | {'召回率(Rec)':<10} | {'训练耗时(s)':<10}")
    print("-" * 85)

    results = []  # 用于最终画图

    # --------------------------------------------------
    # 模型 1: 单棵树 - 信息熵 (模拟 C4.5)
    # --------------------------------------------------
    name_1 = "单棵树-信息熵 (模拟C4.5)"
    model_1 = DecisionTreeClassifier(criterion='entropy', random_state=42)

    start_time = time.time()
    model_1.fit(X_train, y_train)
    time_1 = time.time() - start_time

    pred_1 = model_1.predict(X_test)
    acc_1 = accuracy_score(y_test, pred_1)
    pre_1 = precision_score(y_test, pred_1, average='weighted')
    rec_1 = recall_score(y_test, pred_1, average='weighted')
    print(f"{name_1:<25} | {acc_1:.4f}     | {pre_1:.4f}     | {rec_1:.4f}     | {time_1:.4f}")
    results.append({"Model": name_1, "Accuracy": acc_1})

    # --------------------------------------------------
    # 模型 2: 单棵树 - 基尼指数 (标准 CART)
    # --------------------------------------------------
    name_2 = "单棵树-基尼指数 (CART)"
    model_2 = DecisionTreeClassifier(criterion='gini', random_state=42)

    start_time = time.time()
    model_2.fit(X_train, y_train)
    time_2 = time.time() - start_time

    pred_2 = model_2.predict(X_test)
    acc_2 = accuracy_score(y_test, pred_2)
    pre_2 = precision_score(y_test, pred_2, average='weighted')
    rec_2 = recall_score(y_test, pred_2, average='weighted')
    print(f"{name_2:<25} | {acc_2:.4f}     | {pre_2:.4f}     | {rec_2:.4f}     | {time_2:.4f}")
    results.append({"Model": name_2, "Accuracy": acc_2})

    # --------------------------------------------------
    # 模型 3: 随机森林 (Random Forest)
    # --------------------------------------------------
    name_3 = "随机森林 (Random Forest)"
    model_3 = RandomForestClassifier(n_estimators=100, random_state=42)

    start_time = time.time()
    model_3.fit(X_train, y_train)
    time_3 = time.time() - start_time

    pred_3 = model_3.predict(X_test)
    acc_3 = accuracy_score(y_test, pred_3)
    pre_3 = precision_score(y_test, pred_3, average='weighted')
    rec_3 = recall_score(y_test, pred_3, average='weighted')
    print(f"{name_3:<25} | {acc_3:.4f}     | {pre_3:.4f}     | {rec_3:.4f}     | {time_3:.4f}")
    results.append({"Model": name_3, "Accuracy": acc_3})

    # --------------------------------------------------
    # 模型 4: 提升法 (AdaBoost)
    # --------------------------------------------------
    name_4 = "提升法 (AdaBoost)"
    base_estimator_ada = DecisionTreeClassifier(max_depth=3)
    model_4 = AdaBoostClassifier(estimator=base_estimator_ada, n_estimators=100, random_state=42)

    start_time = time.time()
    model_4.fit(X_train, y_train)
    time_4 = time.time() - start_time

    pred_4 = model_4.predict(X_test)
    acc_4 = accuracy_score(y_test, pred_4)
    pre_4 = precision_score(y_test, pred_4, average='weighted')
    rec_4 = recall_score(y_test, pred_4, average='weighted')
    print(f"{name_4:<25} | {acc_4:.4f}     | {pre_4:.4f}     | {rec_4:.4f}     | {time_4:.4f}")
    results.append({"Model": name_4, "Accuracy": acc_4})

    # --------------------------------------------------
    # 模型 5: 梯度提升树 (GBDT)
    # --------------------------------------------------
    name_5 = "梯度提升树 (GBDT)"
    model_5 = GradientBoostingClassifier(n_estimators=100, random_state=42)

    start_time = time.time()
    model_5.fit(X_train, y_train)
    time_5 = time.time() - start_time

    pred_5 = model_5.predict(X_test)
    acc_5 = accuracy_score(y_test, pred_5)
    pre_5 = precision_score(y_test, pred_5, average='weighted')
    rec_5 = recall_score(y_test, pred_5, average='weighted')
    print(f"{name_5:<25} | {acc_5:.4f}     | {pre_5:.4f}     | {rec_5:.4f}     | {time_5:.4f}")
    results.append({"Model": name_5, "Accuracy": acc_5})

    print("-" * 85)

    # ==========================================
    # 模块 4: 生成准确率对比图表
    # ==========================================
    print("\n[4/5] 正在生成结果对比图表...")

    df_results = pd.DataFrame(results)
    plt.figure(figsize=(10, 6))
    colors = ['#bdc3c7', '#95a5a6', '#2ecc71', '#e74c3c', '#3498db']
    bars = plt.bar(df_results["Model"], df_results["Accuracy"], color=colors, width=0.5)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.01, f"{yval * 100:.1f}%",
                 ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.ylim(0.75, 1.05)
    plt.title("图3：树模型全家族 10分类手写数字识别 准确率对比", fontsize=15, pad=15)
    plt.ylabel("测试集准确率", fontsize=12)
    plt.xticks(rotation=15)
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig("03_benchmark_results.png", dpi=300)
    print("  -> 性能柱状图已保存: '03_benchmark_results.png'")

    # ==========================================
    # 模块 5: 内部树结构窥探可视化
    # ==========================================
    print("\n[5/5] 正在生成内部树结构图...")
    feature_names = [f"像素_{i}" for i in range(X.shape[1])]
    class_names = [str(i) for i in digits.target_names]
    plot_kwargs = {'feature_names': feature_names, 'class_names': class_names, 'filled': True, 'rounded': True,
                   'fontsize': 9}

    fig_tree, axes = plt.subplots(nrows=1, ncols=3, figsize=(24, 8))

    cart_demo = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X, y)
    plot_tree(cart_demo, ax=axes[0], **plot_kwargs)
    axes[0].set_title("1. 单棵 CART 决策树 (max_depth=3)", fontsize=14, fontweight='bold')

    rf_demo = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42).fit(X, y)
    plot_tree(rf_demo.estimators_[0], ax=axes[1], **plot_kwargs)
    axes[1].set_title("2. 随机森林中的 单棵基学习器\n(注意根节点使用的特征通常与图1不同)", fontsize=14,
                      fontweight='bold')

    ada_stump = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=10, random_state=42).fit(
        X, y)
    plot_tree(ada_stump.estimators_[0], ax=axes[2], **plot_kwargs)
    axes[2].set_title("3. AdaBoost 的 极弱分类器 (树桩)\n(仅靠一次切分完成粗略判断)", fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig("04_tree_structures.png", dpi=300)
    print("  -> 内部树结构图已保存: '04_tree_structures.png'\n")

    print("✅ 实验全部完成！即将弹出所有 4 张图表窗口...")
    plt.show()


if __name__ == "__main__":
    run_step_by_step_experiment_with_eda()