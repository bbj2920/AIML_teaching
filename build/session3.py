"""Session 3 - Statistics & your first model: linear regression + scikit-learn (Tips)."""
from concepts import (complexity_curve, cross_validation, distributions, one_hot, r2_visual, residuals,
                      sklearn_api, sklearn_map)
from diagrams import split, workflow
from nb import SETUP, Task, code, code_slide, frag, image_slide, more, slide, sub, title_slide

TITLE = "Session 3: Statistics, scikit-learn & Your First Model"


def slides():
    c = []
    c += title_slide(3, "Statistics, scikit-learn & Your First Model", "Can we predict a restaurant tip?",
                     ["Meet the data: restaurant tips", "Describing data with a few numbers",
                      "What is a model? Fitting a line", "scikit-learn: the ML toolbox",
                      "Train/test split, scores, cross-validation", "Overfitting: memorizing vs. learning"], notes="Recall: Titanic. What was the most surprising finding? What's the difference between "
               "correlation and causation?\n\nTiming guide: data + stats 20, model/line 15, scikit-learn 15, "
               "regression + scores 20, CV/overfitting 10, lab 10.")

    c += image_slide("## The Data Science Workflow", "workflow", workflow({"Model", "Evaluate"}),
                     "**Today: building and evaluating a model.**")

    # ---------- meet the data
    c += slide("""
    # Meet the data: restaurant tips

    - **Who:** one food server, who wrote down details of every table they served
    - **Where / when:** a restaurant in the United States, over about 2½ months, early 1990s
    - **Published in:** *Practical Data Analysis: Case Studies in Business Statistics* (Bryant & Smith, 1995)
    - **What:** **244 tables**: the bill, the tip, and facts about the group

    **Our question:** can we predict the tip from the bill and other facts?
    """, notes="Why would a server care? To understand which shifts and tables earn the most.")
    c += sub("""
    ### Data dictionary

    | Column | Meaning | Type |
    |---|---|---|
    | `total_bill` | bill in dollars, including tax | numeric (continuous) |
    | `tip` | tip in dollars | numeric (continuous): **the target** |
    | `sex` | sex of the person who paid | categorical |
    | `smoker` | was there a smoker in the group? (Yes/No) | categorical |
    | `day` | Thur, Fri, Sat or Sun | categorical (ordinal-ish) |
    | `time` | Lunch or Dinner | categorical |
    | `size` | number of people at the table | numeric (discrete) |
    """)
    c += sub("""
    ### Before trusting the data, ask...

    - **One server, one restaurant, 1990s.** Would the pattern hold at a different restaurant? Today?
    - **Only Thursday to Sunday.** No Monday–Wednesday data at all.
    - **Self-recorded.** Could the server have made mistakes or skipped tables?
    - **Small:** 244 rows. Fine for learning; a real business would want much more.

    > A model can only learn about the world its data came from.
    """)
    c += code_slide("### Load and look", SETUP + """
    tips = pd.read_csv("data/tips.csv")
    print(tips.shape)
    tips.head()
    """)

    # ---------- statistics
    c += slide("""
    # Describing data with a few numbers

    | Statistic | Meaning | Tip example |
    |---|---|---|
    | **Mean** | the average: add up, divide by count | the "fair share" tip |
    | **Median** | the middle value when sorted | half the tips are below this |
    | **Mode** | the most common value | the tip people leave most often |
    | **Standard deviation** | how spread out values are (a typical distance from the mean) | do tips vary a lot? |
    | **Percentiles / quartiles** | the value below which X% of data falls | 25% of tips are below Q1 |
    | **Outlier** | a value far from the rest | a $10 tip |
    """)
    c += image_slide("### What these look like", "distributions", distributions(),
                     "When data is **skewed**, the mean gets pulled toward the long tail. The **median** "
                     "is the better 'typical' value.", kind="subslide",
                     notes="Income is the classic example: a few billionaires pull the mean up, "
                           "so news reports usually quote median income.")
    c += code_slide("### The numbers for tips", """
    tips["tip"].agg(["mean", "median", "std", "min", "max"]).round(2)
    """)
    c += code("""
    tips["tip"].quantile([0.25, 0.50, 0.75])      # the quartiles Q1, median, Q3
    """)
    c += code_slide("### Mean vs. median on a chart", """
    sns.histplot(tips["tip"], bins=25, color="#86b6ef")
    plt.axvline(tips["tip"].mean(), color="#eb6834", lw=3, label=f"mean   ${tips['tip'].mean():.2f}")
    plt.axvline(tips["tip"].median(), color="#0d366b", lw=3, ls="--",
                label=f"median ${tips['tip'].median():.2f}")
    plt.xlabel("Tip ($)")
    plt.legend();
    """, notes="A few big tips pull the mean to the right of the median: tips are right-skewed.")
    c += code_slide("### Comparing groups: tips by day", """
    sns.boxplot(data=tips, x="day", y="tip", order=["Thur", "Fri", "Sat", "Sun"], color="#9ec5f4")
    plt.ylabel("Tip ($)");
    """, notes="Review box plot reading from Session 2: box = middle 50%, line = median, dots = outliers.")

    # ---------- what is a model
    c += slide("""
    # What is a model?

    A **model** is a simple rule, learned from data, that turns inputs into a prediction.
    """) + frag("""
    $$\\text{tip} = \\text{slope} \\times \\text{bill} + \\text{intercept}$$

    This is just the line $y = mx + b$ from algebra class!

    - **slope**: how many extra dollars of tip per extra dollar of bill
    - **intercept**: the tip the line predicts for a $0 bill
    """) + frag("""
    **Learning** = finding the slope and intercept that make the line fit the data best.

    *"All models are wrong, but some are useful."* (statistician George Box)
    """)
    c += code_slide("### Does the bill predict the tip?", """
    sns.scatterplot(data=tips, x="total_bill", y="tip", s=50)
    plt.xlabel("Total bill ($)")
    plt.ylabel("Tip ($)");
    """)
    c += code("""
    tips["total_bill"].corr(tips["tip"])     # correlation r: -1 to +1
    """, notes="r ≈ 0.68: a moderately strong positive straight-line relationship.")

    c += code_slide("### Your turn: guess the line", """
    def try_line(slope, intercept):
        predicted = slope * tips["total_bill"] + intercept
        error = (tips["tip"] - predicted).abs().mean()          # average miss in dollars
        sns.scatterplot(data=tips, x="total_bill", y="tip", s=40, alpha=0.6)
        xs = np.array([0, 52])
        plt.plot(xs, slope * xs + intercept, color="#eb6834", lw=3)
        plt.title(f"tip = {slope} × bill + {intercept}   →   average miss ${error:.2f}")
        plt.xlabel("Total bill ($)"); plt.ylabel("Tip ($)")

    try_line(slope=0.20, intercept=0)
    """, notes="Let the student try 3-4 guesses (e.g. 0.15/0.5, 0.1/1). Make it a game: lowest average miss wins.")
    c += code("""
    try_line(slope=0.10, intercept=1.0)       # ← change these numbers!
    """)
    c += image_slide("### How does the computer pick the best line?", "residuals", residuals(),
                     """
                     Each red line is a **residual**: real value − predicted value.
                     **Least squares** squares every residual (so misses above and below both count, and big misses
                     count extra) and finds the line where their total is smallest.
                     """, kind="subslide")
    c += code_slide("### The computer's best line: `np.polyfit`", """
    slope, intercept = np.polyfit(tips["total_bill"], tips["tip"], deg=1)
    print(f"best line: tip = {slope:.3f} × bill + {intercept:.3f}")
    try_line(round(slope, 3), round(intercept, 3))
    """, notes="Did the student beat it on 'average miss'? Possibly! It optimizes squared error, "
               "a slightly different score. Interpret: about 10.5 cents of tip per extra dollar, plus ~92 cents.")

    # ---------- supervised learning + split
    c += slide("""
    ## Supervised learning

    We give the model **examples with the right answers** and it learns the pattern.

    | Symbol | Name | Tips example | Shape |
    |---|---|---|---|
    | `X` | **features**: what we know | bill, party size, day | a table (rows × columns) |
    | `y` | **target**: what we predict | tip | one column |
    """) + frag("""
    *Classification* when `y` is a category (spam / not spam);
    **regression** when `y` is a number (a tip, a price, a temperature). Today: **regression**.
    """)
    c += image_slide("## Train / test split", "split", split(),
                     """
                     **Analogy:** if you study by memorizing the exact test questions, you'd ace that test,
                     but have you learned anything? We grade the model on questions it has **never seen**.

                     The split is **random** (so both parts look alike); `random_state=42` makes the random split
                     repeatable, so everyone gets the same result.
                     """, notes="This is the single most important idea in machine learning evaluation.")

    # ---------- scikit-learn
    c += slide("""
    # scikit-learn: the machine-learning toolbox

    - Free, open-source Python library (`import sklearn`), started in **2007**
    - Used everywhere: by beginners, scientists, and companies like Spotify and J.P. Morgan
    - Built on **numpy** (fast math) and works directly with **pandas** tables
    - Dozens of models, plus tools for preparing data, splitting it, and scoring results
    - Excellent documentation with examples: **scikit-learn.org**

    **Its superpower:** every model works the same way. Learn the pattern once, use it for all of them.
    """, notes="Deep learning uses other libraries (PyTorch, TensorFlow), but for tables of data "
               "scikit-learn is usually the first choice.")
    c += image_slide("### What's inside: the main modules", "sklearn_map", sklearn_map(),
                     "You import what you need: `from sklearn.linear_model import LinearRegression`",
                     kind="subslide",
                     notes="Today: model_selection, linear_model, metrics. Session 4: neighbors, tree, "
                           "preprocessing, pipeline, and a peek at cluster and ensemble.")
    c += image_slide("### The one pattern to remember", "sklearn_api", sklearn_api(), kind="subslide",
                     notes="X is 2-D (a table) even with one feature; y is 1-D. This is the #1 beginner error.")
    c += sub("""
    ### The recipe (the same for every model)

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression        # 0. import a model class
    from sklearn.metrics import mean_absolute_error

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)  # 1. split

    model = LinearRegression()            # 2. create (choose settings here)
    model.fit(X_train, y_train)           # 3. fit = learn from the training data
    y_pred = model.predict(X_test)        # 4. predict on data it hasn't seen
    mean_absolute_error(y_test, y_pred)   # 5. evaluate: compare predictions with the truth
    ```

    Swap `LinearRegression()` for `DecisionTreeRegressor()` or `KNeighborsRegressor()`
    and **nothing else changes**.
    """)
    c += sub("""
    ### scikit-learn vocabulary

    | Word | Meaning | Example |
    |---|---|---|
    | **Estimator** | any object that learns from data with `.fit()` | `LinearRegression()` |
    | **Predictor** | an estimator that can `.predict()` | every model |
    | **Transformer** | an estimator that changes data with `.transform()` | `StandardScaler()` (Session 4) |
    | **Hyperparameter** | a setting **you** choose before fitting | `max_depth=3`, `n_neighbors=5` |
    | **Learned attribute** | numbers the model **found** during fit; names end in `_` | `coef_`, `intercept_` |
    """, notes="The trailing underscore is a convention: anything ending in _ only exists after .fit().")

    # ---------- regression with sklearn
    c += code_slide("## Linear regression with scikit-learn: 1. split", """
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression

    X = tips[["total_bill"]]          # double brackets → a table (2-D)
    y = tips["tip"]                   # single brackets → a column (1-D)
    print("X shape:", X.shape, "  y shape:", y.shape)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(len(X_train), "training rows,", len(X_test), "test rows")
    """, kind="slide", notes="Try X = tips['total_bill'] (single brackets) during class to see the error message. "
                             "Learning to read errors is part of the job.")
    c += code_slide("### 2–4. create → fit → predict", """
    model = LinearRegression()
    model.fit(X_train, y_train)                       # learn slope + intercept
    print(f"learned: tip = {model.coef_[0]:.3f} × bill + {model.intercept_:.3f}")

    predictions = model.predict(X_test)               # the 'final exam'
    pd.DataFrame({"bill": X_test["total_bill"], "real tip": y_test,
                  "predicted": predictions.round(2), "miss": (y_test - predictions).round(2)}).head(8)
    """, notes="Every scikit-learn model works the same way: create → fit → predict. Learn it once, use it everywhere.")
    c += code_slide("### Predicted vs. real", """
    plt.scatter(y_test, predictions, s=50)
    plt.plot([0, 7], [0, 7], color="#0b0b0b", lw=2, ls="--", label="perfect prediction")
    plt.xlabel("Real tip ($)"); plt.ylabel("Predicted tip ($)")
    plt.legend(); plt.title("Points near the dashed line = good predictions");
    """, notes="The model under-predicts big tips: it can't know who's a generous tipper.")

    c += sub("""
    ### 5. How good is it? Three scores

    | Score | Formula idea | Meaning | Better when |
    |---|---|---|---|
    | **MAE** (mean absolute error) | average of \\|real − predicted\\| | average miss, in dollars | smaller |
    | **RMSE** (root mean squared error) | √(average of (real − predicted)²) | like MAE, but big misses count extra | smaller |
    | **R²** | 1 − (model's squared error ÷ baseline's) | fraction of the variation explained | closer to 1 |
    """)
    c += image_slide("### R² compares your model with a lazy baseline", "r2_visual", r2_visual(), kind="subslide",
                     notes="Baseline = always guess the average tip. R² = 0 means no better than that; "
                           "R² = 1 means perfect; R² < 0 means worse than guessing the average!")
    c += code_slide("### The scores for our model", """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    def score(y_true, y_pred):
        return {"MAE": round(mean_absolute_error(y_true, y_pred), 3),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
                "R2": round(r2_score(y_true, y_pred), 3)}

    score(y_test, predictions)
    """, notes="Interpret out loud: 'on average our tip prediction is off by about 62 cents, and the bill explains "
               "about half of the variation in tips.'")

    # ---------- more features
    c += image_slide("## More features: text columns must become numbers", "one_hot", one_hot(),
                     "This is called **one-hot encoding**. pandas does it with `pd.get_dummies`; "
                     "scikit-learn has `OneHotEncoder`.", notes="drop_first avoids a redundant column.")
    c += code("""
    X_all = pd.get_dummies(tips.drop(columns="tip"), drop_first=True, dtype=int)
    X_all.head()
    """)
    c += code_slide("### Does adding features help?", """
    results = {}
    for name, cols in {"bill only": ["total_bill"],
                       "bill + size": ["total_bill", "size"],
                       "everything": list(X_all.columns)}.items():
        Xtr, Xte, ytr, yte = train_test_split(X_all[cols], y, test_size=0.2, random_state=42)
        m = LinearRegression().fit(Xtr, ytr)
        results[name] = score(yte, m.predict(Xte))

    pd.DataFrame(results).T
    """, notes="Here 'everything' is not better: more features ≠ better model. "
               "Same random_state → same split, so the comparison is fair.")
    c += code_slide("### What did the full model learn?", """
    full = LinearRegression().fit(X_all, y)
    pd.Series(full.coef_, index=X_all.columns).round(3).sort_values()
    """, notes="Each coefficient = change in predicted tip when that feature goes up by 1, holding the others fixed. "
               "e.g. each extra person ≈ +18 cents. Small coefficients on day/smoker = little effect.")

    # ---------- cross-validation
    c += image_slide("## One split can be lucky: cross-validation", "cross_validation", cross_validation(),
                     notes="With only 49 test rows, one split's score depends on which tables landed in the test set.")
    c += code("""
    from sklearn.model_selection import cross_val_score

    for name, cols in {"bill only": ["total_bill"], "everything": list(X_all.columns)}.items():
        mae = -cross_val_score(LinearRegression(), X_all[cols], y, cv=5, scoring="neg_mean_absolute_error")
        print(f"{name:10s} MAE per fold: {mae.round(2)}   average: {mae.mean():.3f}")
    """, notes="scikit-learn always maximizes scores, so error scores come out negative: we flip the sign.")

    # ---------- overfitting
    c += image_slide("## Overfitting vs. underfitting", "complexity_curve", complexity_curve(),
                     """
                     - **Underfit:** too simple to capture the pattern (bad on training *and* test data)
                     - **Overfit:** so flexible it memorizes noise (great on training data, bad on new data)
                     - The goal is the **sweet spot**, found by checking **test** error
                     """, notes="This picture is the heart of machine learning. Training error alone always says "
                                "'more complex is better', which is why we never trust it alone.")
    c += code_slide("### *(Optional)* See it happen on the tips data", """
    from numpy.polynomial import Polynomial

    sample = tips.sample(31, random_state=1).sort_values("total_bill")
    train, test = sample.iloc[::2], sample.iloc[1::2]            # alternate rows
    xs = np.linspace(train["total_bill"].min(), train["total_bill"].max(), 300)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, deg in zip(axes, [0, 1, 10]):
        curve = Polynomial.fit(train["total_bill"], train["tip"], deg)    # a polynomial of this degree
        test_err = np.abs(curve(test["total_bill"]) - test["tip"]).mean()
        ax.scatter(train["total_bill"], train["tip"], label="train", s=50)
        ax.scatter(test["total_bill"], test["tip"], label="test", s=50, marker="s")
        ax.plot(xs, curve(xs), color="#0b0b0b", lw=2)
        ax.set_ylim(0, 11)
        ax.set_xlabel("Total bill ($)", fontsize=13)
        ax.set_title(f"degree {deg}: test miss ${test_err:.2f}", fontsize=14)
    axes[0].legend(fontsize=11);
    """, kind="slide", notes="Degree 0 = a flat line (underfit). Degree 10 bends to chase every training point and "
                             "shoots off the chart between them (overfit): its test miss is the worst. "
                             "Degree 1 generalizes best.")

    c += slide("""
    ## Recap

    - **Mean, median, std, quartiles** summarize a column; skew pulls the mean
    - A **model** is a rule learned from data, e.g. $\\text{tip} = m \\times \\text{bill} + b$;
      least squares minimizes squared residuals
    - **scikit-learn**: import → split → create → `.fit(X_train, y_train)` → `.predict(X_test)` → score
    - `X` is 2-D, `y` is 1-D; hyperparameters are chosen, attributes ending in `_` are learned
    - MAE / RMSE: typical miss; R²: improvement over guessing the average
    - **Cross-validation** gives a steadier score; watch for **overfitting**

    **Now:** `session3_lab.ipynb`
    """)
    return c


def lab():
    return [
        more("""
        # Session 3 Lab: Predicting tips
        """),
        code(SETUP + """
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

tips = pd.read_csv("data/tips.csv")
tips.head()"""),
        Task("Create a new column `tip_pct` = tip ÷ total_bill × 100. What is the mean and median tip percentage? "
             "Which is larger, and what does that tell you about the shape of the distribution?",
             'tips["tip_pct"] = tips["tip"] / tips["total_bill"] * 100\n'
             'tips["tip_pct"].agg(["mean", "median"]).round(1)\n'
             '# mean > median → a few very generous tips pull the mean up (right-skewed)'),
        Task("Which day has the highest average tip percentage? Show it as a bar chart.",
             'sns.barplot(data=tips, x="day", y="tip_pct", errorbar=None, color="#2a78d6",\n'
             '            order=["Thur", "Fri", "Sat", "Sun"])\nplt.ylabel("Average tip (%)");'),
        Task("Train a `LinearRegression` on `total_bill` only (80/20 split, `random_state=42`). "
             "Print the learned slope (`coef_`) and intercept (`intercept_`), then predict the tip for a **$25** "
             "bill and a **$50** bill.",
             'X_train, X_test, y_train, y_test = train_test_split(tips[["total_bill"]], tips["tip"],\n'
             '                                                    test_size=0.2, random_state=42)\n'
             'model = LinearRegression().fit(X_train, y_train)\n'
             'print("slope:", model.coef_[0].round(3), " intercept:", round(model.intercept_, 3))\n'
             'model.predict(pd.DataFrame({"total_bill": [25, 50]})).round(2)'),
        Task("Which **single** feature predicts the tip best: `total_bill` or `size`? "
             "Train one model per feature and compare their test MAE.",
             'for col in ["total_bill", "size"]:\n'
             '    Xtr, Xte, ytr, yte = train_test_split(tips[[col]], tips["tip"], test_size=0.2, random_state=42)\n'
             '    m = LinearRegression().fit(Xtr, ytr)\n'
             '    print(f"{col:12s} MAE = ${mean_absolute_error(yte, m.predict(Xte)):.3f}")'),
        Task("Repeat task 4 with **5-fold cross-validation** (`cross_val_score(..., cv=5, "
             "scoring=\"neg_mean_absolute_error\")`). Does the winner change?",
             'for col in ["total_bill", "size"]:\n'
             '    mae = -cross_val_score(LinearRegression(), tips[[col]], tips["tip"], cv=5,\n'
             '                           scoring="neg_mean_absolute_error")\n'
             '    print(f"{col:12s} average MAE = ${mae.mean():.3f}")'),
        Task("In your own words: why do we test the model on data it did not train on?",
             "If we tested on the training data, the model could just memorize the answers and look perfect. "
             "Testing on unseen data shows how it will do on new customers, which is what we actually care about.",
             answer_is_text=True),
    ]
