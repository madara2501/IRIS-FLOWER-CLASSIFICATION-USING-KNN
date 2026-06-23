# ==========================================================
# IRIS FLOWER CLASSIFICATION USING KNN
# ==========================================================

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def main():

    # ==========================================================
    # 1. LOAD DATASET
    # ==========================================================
    iris = load_iris()

    df = pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    )

    df["species"] = iris.target

    species_map = {
        0: "Setosa",
        1: "Versicolor",
        2: "Virginica"
    }

    df["species_name"] = df["species"].map(species_map)

    print("=" * 60)
    print("IRIS FLOWER CLASSIFICATION PROJECT")
    print("=" * 60)

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nDataset Shape:")
    print(df.shape)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nSpecies Distribution:")
    print(df["species_name"].value_counts())

    # ==========================================================
    # 2. DATA VISUALIZATION
    # ==========================================================
    print("\nGenerating Pair Plot...")

    pair_plot = sns.pairplot(
        df.drop(columns=["species"]),
        hue="species_name",
        palette="Set1"
    )

    pair_plot.fig.suptitle(
        "Iris Flower Pair Plot",
        y=1.02,
        fontsize=16
    )

    pair_plot.savefig("pairplot.png")
    plt.show()

    print("Generating Histograms...")

    df[iris.feature_names].hist(
        figsize=(10, 8),
        bins=15
    )

    plt.suptitle("Feature Distribution")
    plt.tight_layout()
    plt.savefig("histogram.png")
    plt.show()

    # ==========================================================
    # 3. DATA SPLITTING
    # ==========================================================
    X = df[iris.feature_names]
    y = df["species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining Samples :", len(X_train))
    print("Testing Samples  :", len(X_test))

    # ==========================================================
    # 4. MODEL TRAINING
    # ==========================================================
    print("\nTraining KNN Model...")

    model = KNeighborsClassifier(
        n_neighbors=3
    )

    model.fit(X_train, y_train)

    print("Model Training Successful!")

    # ==========================================================
    # 5. MODEL PREDICTION
    # ==========================================================
    y_pred = model.predict(X_test)

    # ==========================================================
    # 6. MODEL EVALUATION
    # ==========================================================
    accuracy = accuracy_score(y_test, y_pred)

    print("\n" + "=" * 60)
    print("MODEL PERFORMANCE")
    print("=" * 60)

    print(f"\nAccuracy Score : {accuracy:.4f}")
    print(f"Accuracy Percentage : {accuracy*100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=iris.target_names
        )
    )

    # ==========================================================
    # 7. CONFUSION MATRIX
    # ==========================================================
    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=iris.target_names,
        yticklabels=iris.target_names
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.savefig("confusion_matrix.png")
    plt.show()

    # ==========================================================
    # 8. SAMPLE PREDICTION
    # ==========================================================
    print("\n" + "=" * 60)
    print("SAMPLE FLOWER PREDICTION")
    print("=" * 60)

    sample_flower = pd.DataFrame(
        [[5.1, 3.5, 1.4, 0.2]],
        columns=iris.feature_names
    )

    prediction = model.predict(sample_flower)

    predicted_species = iris.target_names[prediction[0]]

    print("\nFlower Measurements:")
    print(f"Sepal Length : {sample_flower.iloc[0,0]}")
    print(f"Sepal Width  : {sample_flower.iloc[0,1]}")
    print(f"Petal Length : {sample_flower.iloc[0,2]}")
    print(f"Petal Width  : {sample_flower.iloc[0,3]}")

    print(f"\nPredicted Species : {predicted_species}")

    print("\nProject Executed Successfully!")


# ==========================================================
# MAIN FUNCTION
# ==========================================================
if __name__ == "__main__":
    main()