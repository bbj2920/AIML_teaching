"""Session 4 - Classification + end-to-end mini-project (Iris -> Titanic)."""
from concepts import (confusion_anatomy, knn_boundaries, pipeline_diagram, scaling_effect, sklearn_api,
                      tree_boundaries)
from diagrams import workflow
from nb import SEP, SETUP, Task, code, code_slide, frag, image_slide, more, slide, sub, title_slide
from session2 import CLEAN

TITLE = "Session 4: Classification & Your First Project"

IMPORTS = """
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
""" + SEP


def slides():
    c = []
    c += title_slide(4, "Classification & Your First Project", "From flowers to the Titanic: the full workflow",
                     ["Classification: predicting a category", "k-Nearest Neighbors and Decision Trees",
                      "Accuracy, confusion matrix, precision & recall", "Scaling and pipelines",
                      "Mini-project: the Titanic, end to end", "Ethics, communication, what's next"], notes="Recall: what is the train/test split for? What do fit / predict do? What's overfitting?\n\n"
               "Timing guide: classification + Iris 30, metrics 10, mini-project 35, ethics/wrap-up 15. "
               "Optional slides can be skipped.")

    c += image_slide("## The Data Science Workflow", "workflow",
                     workflow({"Ask a question", "Get data", "Clean", "Explore (EDA)", "Model", "Evaluate",
                               "Communicate"}),
                     "**Today: all of it, start to finish.**")

    c += slide("""
    ## Regression vs. classification

    | | Regression (Session 3) | Classification (today) |
    |---|---|---|
    | Predicts | a **number** | a **category** (a "class") |
    | Example | the tip in dollars | the flower species; survived yes/no |
    | Output of `.predict()` | 2.87 | `"virginica"` or `1` |
    | Scored with | MAE, RMSE, R² | **accuracy**, confusion matrix, precision, recall |
    | Binary vs. multi-class | | 2 classes (survived?) or 3+ (species) |
    """)

    # ---------- meet the data
    c += slide("""
    # Meet the data: Iris flowers

    - **Who:** botanist Edgar Anderson measured the flowers; statistician **Ronald Fisher** made the data
      famous in a **1936** paper
    - **What:** **150 flowers**, exactly **50** of each of three species: *setosa*, *versicolor*, *virginica*
    - **Measurements** (cm): the length and width of the **sepals** (the green leaf-like parts under the flower)
      and the **petals** (the colored parts)
    - Probably the most-used dataset in the history of statistics and machine learning
    """, notes="Small, clean, no missing values: ideal for seeing how classifiers think. "
               "Real data is never this tidy, as we saw with the Titanic.")
    c += sub("""
    ### Data dictionary

    | Column | Meaning | Type |
    |---|---|---|
    | `sepal_length`, `sepal_width` | size of the sepal, in cm | numeric |
    | `petal_length`, `petal_width` | size of the petal, in cm | numeric |
    | `species` | setosa, versicolor or virginica | categorical: **the target** |

    **Balanced classes** (50 / 50 / 50): guessing gets only 33% right, so accuracy is easy to interpret.
    """)

    c += code_slide("## Load and look", SETUP + IMPORTS + """
    iris = pd.read_csv("data/iris.csv")
    iris.sample(5, random_state=0)
    """, kind="slide")
    c += code_slide("### Which measurements separate the species?", """
    iris.groupby("species").mean().round(2)
    """)
    c += code_slide("### Petals separate the species", """
    order = ["setosa", "versicolor", "virginica"]
    sns.scatterplot(data=iris, x="petal_length", y="petal_width", hue="species", hue_order=order, s=60)
    plt.xlabel("Petal length (cm)"); plt.ylabel("Petal width (cm)");
    """, notes="Setosa is completely separate. Versicolor and virginica overlap a little: that's where mistakes will happen.")

    # ---------- kNN
    c += slide("""
    ## Model 1: k-Nearest Neighbors (k-NN)

    To classify a new flower:
    1. Measure the **distance** from it to every flower in the training data
    2. Find the **k** closest ones (its "neighbors")
    3. Let them **vote**: the majority species wins

    *"Tell me who your neighbors are, and I'll tell you who you are."*
    """) + frag("""
    **Distance** = the Pythagorean theorem from geometry class:
    $$d = \\sqrt{(\\text{length}_1 - \\text{length}_2)^2 + (\\text{width}_1 - \\text{width}_2)^2}$$
    With 4 features, just add more squared terms under the root.

    > **d** = how far apart two flowers are (in cm). **k** = how many of the closest flowers get a vote.
    """)
    c += code_slide("### Watching k-NN vote", """
    new = np.array([4.9, 1.6])          # a new flower's petal length & width
    dist = np.sqrt((iris["petal_length"] - new[0])**2
                   + (iris["petal_width"] - new[1])**2)
    nearest = iris.loc[dist.nsmallest(5).index]

    sns.scatterplot(data=iris, x="petal_length", y="petal_width",
                    hue="species", hue_order=order, s=60, alpha=0.5)
    plt.scatter(nearest["petal_length"], nearest["petal_width"],
                s=260, facecolors="none", edgecolors="black", lw=2)
    plt.scatter(*new, marker="*", s=500, color="black")
    plt.xlabel("Petal length (cm)"); plt.ylabel("Petal width (cm)")
    plt.title("The 5 nearest neighbors vote");
    nearest["species"].value_counts()
    """, notes="This point sits on the border between versicolor and virginica: a close vote.")
    c += image_slide("### The map k-NN draws: decision boundaries", "knn_boundaries", knn_boundaries(),
                     "Every point in each colored region would be classified as that species. "
                     "**k is a hyperparameter**: small k = wiggly (can overfit), large k = too smooth (underfits).",
                     kind="subslide")
    c += code_slide("### Draw the three maps yourself", """
    from sklearn.inspection import DecisionBoundaryDisplay

    X2 = iris[["petal_length", "petal_width"]]           # 2 features -> a flat map
    colors = ["tab:blue", "tab:orange", "tab:green"]     # setosa, versicolor, virginica

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)   # 1 row, 3 panels
    for ax, k in zip(axes, [1, 15, 100]):                            # one panel per k
        model = KNeighborsClassifier(n_neighbors=k).fit(X2, iris["species"])
        DecisionBoundaryDisplay.from_estimator(model, X2, response_method="predict",
                                               multiclass_colors=colors, alpha=0.3, ax=ax)
        sns.scatterplot(data=iris, x="petal_length", y="petal_width", hue="species",
                        palette=colors, ax=ax, legend=(k == 1))
        ax.set_title(f"k = {k}")
    plt.tight_layout()
    """, notes="plt.subplots(1, 3) makes 3 panels; zip pairs each panel with a k; ax=ax says which panel to "
               "draw in (without it everything lands in the last one); the same colors list goes to the "
               "regions and the dots so they match. X2, not X: X is reused for all 4 features next.")

    c += code_slide("### k-NN in scikit-learn: same recipe as Session 3", """
    X = iris.drop(columns="species")          # all 4 measurements
    y = iris["species"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    knn = KNeighborsClassifier(n_neighbors=5)  # create (k = 5)
    knn.fit(X_train, y_train)                  # fit: for k-NN this just stores the training data!
    y_pred = knn.predict(X_test)               # predict
    accuracy_score(y_test, y_pred)             # fraction predicted correctly
    """, notes="stratify=y keeps the same mix of species in train and test. "
               "k-NN is a 'lazy learner': all the work happens at predict time.")
    c += code_slide("### What should k be? Let the test data decide", """
    ks = range(1, 31)
    acc = [accuracy_score(y_test, KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train).predict(X_test))
           for k in ks]
    plt.plot(ks, acc, marker="o", lw=2)
    plt.xlabel("k (number of neighbors)"); plt.ylabel("Test accuracy")
    plt.title("Accuracy for each k");
    """, notes="Careful: if we pick k by looking at the test set, the test set is no longer 'unseen'. "
               "The proper way is cross-validation on the training data (optional slide later).")

    # ---------- trees
    c += slide("""
    ## Model 2: Decision Tree

    Like the game **20 Questions**: a chain of yes/no questions.

    *Is the petal narrower than 0.7 cm?* → yes → **setosa**
    → no → *Is it narrower than 1.55 cm?* → yes → *Is it shorter than 4.95 cm?* → yes → **versicolor** …

    (These are the exact questions our tree will learn on the next slide.)
    """) + frag("""
    **How does it choose the questions?** It tries every feature and every cut-off, and picks the one that makes
    the two groups **as pure as possible** (ideally each group is one species).
    It measures purity with a score called **Gini impurity**: 0 = perfectly pure.
    """)
    c += code_slide("### A tree in scikit-learn", """
    tree = DecisionTreeClassifier(max_depth=3, random_state=0)
    tree.fit(X_train, y_train)
    print("test accuracy:", round(accuracy_score(y_test, tree.predict(X_test)), 3))

    plt.figure(figsize=(14, 6))
    plot_tree(tree, feature_names=list(X.columns), class_names=list(tree.classes_), filled=True,
              impurity=False, fontsize=10);
    """, notes="Read the boxes: the question, samples = how many flowers reach this box, value = how many of each "
               "species. Trees are easy to explain, which matters in medicine, banking and law.")
    c += image_slide("### The map a tree draws", "tree_boundaries", tree_boundaries(), kind="subslide",
                     notes="Compare with k-NN's curvy regions: the tree only makes straight cuts. "
                           "max_depth is the tree's main hyperparameter.")
    c += code_slide("### Which measurements mattered most?", """
    pd.Series(tree.feature_importances_, index=X.columns).sort_values().plot.barh(color="#2a78d6")
    plt.xlabel("Importance (share of the purity gained)");
    """)

    # ---------- metrics
    c += code_slide("## Where does it make mistakes? The confusion matrix", """
    ConfusionMatrixDisplay.from_estimator(knn, X_test, y_test, cmap="Blues", colorbar=False)
    plt.grid(False);
    """, kind="slide", notes="Rows = the truth, columns = the prediction. The diagonal = correct. "
                             "Off-diagonal cells show which species get mixed up: versicolor vs virginica.")
    c += image_slide("### Reading a yes/no confusion matrix", "confusion_anatomy", confusion_anatomy(),
                     kind="subslide",
                     notes="For a cancer test, missing a sick patient (false negative) is far worse than a false alarm, "
                           "so we care about recall. For a spam filter, sending a real email to spam (false positive) "
                           "is worse, so we care about precision.")
    c += sub("""
    ### Why accuracy alone can fool you

    Suppose **1 in 500** credit-card purchases is fraud.

    A "model" that **always says "not fraud"** is right on 499 of 500 purchases:
    **99.8% accuracy**, and it catches **zero** fraud. Its recall is 0%.

    When one class is rare (fraud, disease, earthquakes), always look at the **confusion matrix,
    precision and recall**, and compare with a **baseline**.
    """, notes="This is called the accuracy paradox / class imbalance.")

    # ---------- mini project
    c += slide("""
    # Mini-project: Could a model predict who survived the Titanic?

    **You drive. I coach.** We follow the workflow step by step:

    <div class="ds-steps"><span>1 · Question</span><span>2 · Data</span><span>3 · Clean</span><span>4 · Features</span><span>5 · Split</span><span>6 · Baseline</span><span>7 · Model</span><span>8 · Evaluate</span><span>9 · Improve</span><span>10 · Communicate</span></div>

    > **Goal:** beat the "everyone died" baseline, and be able to explain *why* the model decides what it does.
    """, notes="Let the student type. Each step below has a ready answer if they get stuck. "
               "This is also Kaggle's most famous beginner competition.")
    c += code_slide("### Steps 1-3: question, data, clean (from Session 2)", CLEAN + """
    df.head()
    """, notes="Question: given what we know about a passenger, can we predict survival?")
    c += code_slide("### Step 4: features: turn everything into numbers", """
    features = pd.get_dummies(df.drop(columns="survived"), columns=["sex", "embarked"],
                              drop_first=True, dtype=int)
    target = df["survived"]
    features.head()
    """, notes="sex_male: 1 = male. embarked_Q / embarked_S: 0/0 means Cherbourg.")
    c += code_slide("### Step 5: split", """
    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2,
                                                        random_state=42, stratify=target)
    X_train.shape, X_test.shape
    """)
    c += code_slide("### Step 6: a baseline: the dumbest possible model", """
    baseline = (y_test == 0).mean()          # predict 'did not survive' for everyone
    print(f"Baseline accuracy: {baseline:.1%}")
    """, notes="KEY IDEA: 62% accuracy for free. A model is only impressive if it beats the baseline.")
    c += code_slide("### Step 7a: a decision tree", """
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_train, y_train)
    print(f"decision tree: {accuracy_score(y_test, tree.predict(X_test)):.1%}")
    """)
    c += slide("""
    ### The tree beats the baseline: 79.3% vs. 61.5%

    | Number | What it is | How we get it |
    |---|---|---|
    | **891** | all passengers in our cleaned table | `df` |
    | **179** | the **test set**: hidden from the model, used only to score it | 20% of 891 = 178.2, rounded **up** |
    | **712** | the **training set**: the passengers the model learns from | 891 − 179 |
    | **110** | test passengers who **died** (the other **69** survived) | `(y_test == 0).sum()` |
    | **61.5%** | the **baseline**: say "died" for everyone | right 110 times out of 179: 110 ÷ 179 |
    | **79.3%** | the **decision tree** | right **142** times out of 179: 142 ÷ 179 |

    - **`stratify=target`** keeps the test set like the whole ship: 549 of 891 died (61.6%), and 110 of 179 (61.5%).
    - Three yes/no questions gave **32 more** correct answers than the baseline (+18 points).
      A model with 65% would sound OK, but would hardly beat no model at all.
    - **Careful:** accuracy doesn't say *which* group we get wrong. The confusion matrix will.
    """, notes="Ask first: if we guess 'died' for every test passenger, how many do we get right? (110 of 179.) "
               "Say it plainly: we hid 179 passengers from the model. 110 of them died. Guess 'died' for "
               "everyone and you're right 110 times out of 179, which is 61.5%. Any real model must do "
               "better than that. The tree gets 142 right.")
    c += image_slide("### Step 7b: k-NN needs feature scaling", "scaling_effect", scaling_effect(),
                     "k-NN measures **distance**, so a column with big numbers (fare, up to £512) drowns out "
                     "small ones (sex: 0 or 1). **StandardScaler** rescales every column to mean 0, spread 1.",
                     kind="subslide", notes="Trees don't need scaling: they only ask 'bigger or smaller than X?' "
                                            "about one column at a time.")
    c += image_slide("### Pipelines: chain the steps into one model", "pipeline_diagram", pipeline_diagram(),
                     """
                     A pipeline **fits the scaler on the training data only**, then reuses those settings
                     on the test data. Scaling before splitting would let test information **leak**
                     into training, which is called *data leakage*.
                     """, kind="subslide")
    c += code("""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)).fit(X_train, y_train)
    print(f"k-NN (scaled): {accuracy_score(y_test, knn.predict(X_test)):.1%}")
    """)
    c += code_slide("### The same model, step by step (no pipeline)", """
    scaler = StandardScaler()
    scaler.fit(X_train)                       # 1. learn each column's mean & spread: TRAINING data only
    X_train_s = scaler.transform(X_train)     # 2. rescale the training data
    knn_hand = KNeighborsClassifier(n_neighbors=7)
    knn_hand.fit(X_train_s, y_train)          # 3. train k-NN on the scaled training data

    X_test_s = scaler.transform(X_test)       # 4. rescale the test data with the SAME settings
    pred = knn_hand.predict(X_test_s)         # 5. predict
    print(f"by hand:  {accuracy_score(y_test, pred):.1%}")
    print(f"pipeline: {accuracy_score(y_test, knn.predict(X_test)):.1%}")
    """, notes="Same five steps, same answer. Ask: at step 4, why transform and not fit_transform? "
               "(Fitting on the test set would let it change the settings: leakage.)")
    c += slide("""
    ### By hand vs. pipeline: who does each step?

    | Step | By hand (you write it) | Pipeline (done for you) |
    |---|---|---|
    | 1. Learn mean & spread | `scaler.fit(X_train)` | inside `knn.fit(X_train, y_train)` |
    | 2. Rescale training data | `X_train_s = scaler.transform(X_train)` | inside `knn.fit(...)` |
    | 3. Train k-NN | `knn_hand.fit(X_train_s, y_train)` | inside `knn.fit(...)` |
    | 4. Rescale test data | `X_test_s = scaler.transform(X_test)` | inside `knn.predict(X_test)` |
    | 5. Predict | `knn_hand.predict(X_test_s)` | inside `knn.predict(...)` |

    - **Same result**, but the pipeline is **2 lines instead of 7**, and you can't forget step 4
      or scale the test data with the wrong settings.
    - Classic bug by hand: `scaler.fit(X)` on **all** the data before splitting = **data leakage**.
    - A pipeline acts like **one model**, so it works anywhere a model does (e.g. in `cross_val_score`).
    """)
    c += code_slide("### Step 8: evaluate: what kind of mistakes?", """
    ConfusionMatrixDisplay.from_estimator(tree, X_test, y_test, display_labels=["died", "survived"],
                                          cmap="Blues", colorbar=False)
    plt.grid(False);
    """)
    c += code("""
    from sklearn.metrics import classification_report
    print(classification_report(y_test, tree.predict(X_test), target_names=["died", "survived"]))
    """, notes="Read the 'survived' row: precision = when it says survived, how often right; recall = of real "
               "survivors, how many it found. support = how many test passengers in that class.")
    c += code_slide("### What did the tree learn?", """
    plt.figure(figsize=(16, 6))
    plot_tree(tree, feature_names=list(features.columns), class_names=["died", "survived"],
              filled=True, impurity=False, fontsize=9);
    """, notes="Read the first split together: it's sex. Then class / age. The tree rediscovered "
               "'women and children first' on its own.")
    c += code_slide("### Step 9: improve: how deep should the tree be?", """
    depths = range(1, 16)
    train_acc, test_acc = [], []
    for d in depths:
        t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_train, y_train)
        train_acc.append(accuracy_score(y_train, t.predict(X_train)))
        test_acc.append(accuracy_score(y_test, t.predict(X_test)))

    plt.plot(depths, train_acc, marker="o", lw=2, label="training accuracy")
    plt.plot(depths, test_acc, marker="s", lw=2, label="test accuracy")
    plt.xlabel("max_depth"); plt.ylabel("Accuracy"); plt.legend()
    plt.title("Deeper trees memorize the training data");
    """, notes="Same overfitting picture as Session 3: training accuracy climbs toward 100%, "
               "test accuracy stalls and wobbles.")
    c += code_slide("### Step 9: try more models (same recipe!)", """
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier

    models = {
        "baseline (everyone died)": None,
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "k-NN (k=7, scaled)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        "decision tree (depth 3)": DecisionTreeClassifier(max_depth=3, random_state=0),
        "random forest (300 trees)": RandomForestClassifier(n_estimators=300, max_depth=6, random_state=0),
    }
    for name, m in models.items():
        if m is None:
            print(f"{name:28s} {(target == 0).mean():.1%}")
            continue
        cv = cross_val_score(m, features, target, cv=5)          # 5-fold cross-validated accuracy
        print(f"{name:28s} {cv.mean():.1%}  (± {cv.std():.1%})")
    """, notes="Logistic regression: despite the name, a classification model (a line that outputs a probability). "
               "Random forest: hundreds of trees, each trained on a random slice of data, that vote. "
               "Cross-validation here gives a fairer comparison than our single split.")

    c += slide("""
    ## Step 10: communicate

    Write it so a non-data-scientist understands:

    > *"Using 7 facts about 891 passengers, a simple decision tree predicted survival correctly about
    > **8 times out of 10**, versus about 6 out of 10 by guessing. The most important factor was **sex**,
    > then **ticket class** and **age**, consistent with 'women and children first'."*
    """) + frag("""
    Good communication: **the question → the answer in plain words → how sure you are → one chart.**
    Avoid jargon ("recall", "max_depth") unless your audience knows it.
    """)

    c += slide("""
    ## Ethics: who's missing from the data?

    - Our data has **891 of ~2,200** people aboard. The crew is missing entirely. Would the model work for them?
    - A hiring model trained on past hires learns **past bias**. Amazon scrapped such a tool in 2018
      after it learned to downgrade résumés mentioning "women's".
    - Models affect real people: loans, jobs, medical care, policing.

    **Ask every time:** Who collected this data? Who is missing? Who could be harmed by a wrong prediction?
    """)

    c += image_slide("## scikit-learn recap: one pattern, many models", "sklearn_api", sklearn_api(),
                     """
                     | You used | Module | Kind |
                     |---|---|---|
                     | `LinearRegression`, `LogisticRegression` | `linear_model` | regression / classification |
                     | `KNeighborsClassifier` | `neighbors` | classification |
                     | `DecisionTreeClassifier`, `RandomForestClassifier` | `tree`, `ensemble` | classification |
                     | `StandardScaler`, `make_pipeline` | `preprocessing`, `pipeline` | data preparation |
                     | `train_test_split`, `cross_val_score` | `model_selection` | evaluation |
                     """)

    c += slide("""
    ## Course recap: the workflow

    | Step | What you learned | Tools |
    |---|---|---|
    | Ask | turn curiosity into a specific question | |
    | Get data | load CSVs; read the data dictionary; ask who's missing | `pd.read_csv` |
    | Clean | missing values, duplicates, outliers, columns | `isna`, `fillna`, IQR rule |
    | Explore | summaries, groups and charts | `groupby`, `crosstab`, seaborn |
    | Model | regression & classification | scikit-learn: linear, k-NN, trees |
    | Evaluate | honest scores on unseen data; baselines | split, cross-validation, MAE, accuracy, recall |
    | Communicate | plain words + one chart | |
    """)
    c += sub("""
    ## Where to go next

    - **Kaggle** (kaggle.com): free datasets, the *Titanic* competition, and free *Kaggle Learn* courses
    - **Python Data Science Handbook** by Jake VanderPlas: free online
    - **scikit-learn.org**: the user guide and examples gallery
    - **Data sources:** Our World in Data, data.gov, your school or city's open data
    - **Project idea:** pick a question you care about (sports, music, games, climate),
      find a dataset, and follow the 7 steps. Then show someone!
    """)
    return c


def lab():
    return [
        more("""
        # Session 4 Lab: Classification
        Tasks 1-2 practise on Iris and Penguins; tasks 3+ improve the Titanic model.
        """),
        code(SETUP + IMPORTS + CLEAN + """
iris = pd.read_csv("data/iris.csv")
penguins = pd.read_csv("data/penguins.csv").dropna()"""),
        Task("Train decision trees on Iris with `max_depth` = 1, 2, 3, 5 and 10 "
             "(70/30 split, `random_state=42`, `stratify=y`). Print the test accuracy for each. Which depth is enough?",
             'X = iris.drop(columns="species"); y = iris["species"]\n'
             'X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)\n'
             'for d in [1, 2, 3, 5, 10]:\n'
             '    t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_train, y_train)\n'
             '    print(d, round(accuracy_score(y_test, t.predict(X_test)), 3))'),
        Task("Back to Session 1: build a k-NN classifier for **penguin species** using the four numeric columns. "
             "What test accuracy do you get? (Bonus: add `StandardScaler` in a pipeline. Does it help? Why?)",
             'from sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\n'
             'cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]\n'
             'Xtr, Xte, ytr, yte = train_test_split(penguins[cols], penguins["species"], test_size=0.3,\n'
             '                                      random_state=42, stratify=penguins["species"])\n'
             'plain = KNeighborsClassifier(5).fit(Xtr, ytr)\n'
             'scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(Xtr, ytr)\n'
             'print("plain :", round(accuracy_score(yte, plain.predict(Xte)), 3))\n'
             'print("scaled:", round(accuracy_score(yte, scaled.predict(Xte)), 3))\n'
             '# body_mass_g is in the thousands, so without scaling it dominates the distance'),
        Task("Titanic: build the features and split as in class, then try `max_depth` from 1 to 10. "
             "Which depth gives the best test accuracy? Does a deeper tree always do better?",
             'features = pd.get_dummies(df.drop(columns="survived"), columns=["sex", "embarked"], drop_first=True, dtype=int)\n'
             'Xtr, Xte, ytr, yte = train_test_split(features, df["survived"], test_size=0.2,\n'
             '                                      random_state=42, stratify=df["survived"])\n'
             'for d in range(1, 11):\n'
             '    t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(Xtr, ytr)\n'
             '    print(d, round(accuracy_score(yte, t.predict(Xte)), 3))'),
        Task("Using your best tree, print a `classification_report`. What is the **recall** for survivors? "
             "Explain in words what that number means.",
             'from sklearn.metrics import classification_report\n'
             't = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xtr, ytr)\n'
             'print(classification_report(yte, t.predict(Xte), target_names=["died", "survived"]))\n'
             '# recall for survived = the share of real survivors the model correctly found'),
        Task("Create a new feature `family_size = sibsp + parch` and add it. Does the model improve?",
             'features["family_size"] = df["sibsp"] + df["parch"]\n'
             'Xtr, Xte, ytr, yte = train_test_split(features, df["survived"], test_size=0.2,\n'
             '                                      random_state=42, stratify=df["survived"])\n'
             't = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xtr, ytr)\n'
             'round(accuracy_score(yte, t.predict(Xte)), 3)'),
        Task("Write a 3-sentence summary of your best Titanic model for someone who knows nothing about ML: "
             "the question, how well it works compared to guessing, and what mattered most.",
             "We asked whether facts like sex, age and ticket class could predict who survived the Titanic. "
             "A decision tree was right about 8 times in 10, compared to 6 in 10 by always guessing 'did not survive'. "
             "Sex mattered most, followed by ticket class and age.", answer_is_text=True),
    ]
