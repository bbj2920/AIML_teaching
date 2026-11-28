"""Session 2 - Cleaning & Exploratory Data Analysis (Titanic)."""
from concepts import boxplot_anatomy, confounder, correlation_gallery, iqr_multiplier, missing_kinds
from diagrams import workflow
from nb import SEP, SETUP, Task, code, code_slide, frag, image_slide, more, slide, sub, title_slide, two_col

TITLE = "Session 2: Cleaning & Exploring Data"

CLEAN = '''
titanic = pd.read_csv("data/titanic.csv")
df = titanic.drop(columns=["deck", "alive", "class", "who", "adult_male", "embark_town", "alone"])
df["age"] = df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
''' + SEP


def slides():
    c = []
    c += title_slide(2, "Cleaning & Exploring Data", "Who survived the Titanic, and how sure can we be?",
                     ["Meet the data: the Titanic passengers", "Why real data is messy",
                      "Cleaning: missing values, duplicates, outliers", "Exploring (EDA): who survived?",
                      "Correlation is not causation", "Lab: three data-backed findings"], notes="Quick recall: what are the 3 questions for any ML system? (data in, prediction out, type). "
               "What's a feature? A target?\n\nTiming guide: data intro 10, cleaning 30, EDA 30, correlation 10, lab 10.")

    c += image_slide("## The Data Science Workflow", "workflow", workflow({"Clean", "Explore (EDA)"}),
                     "**Today: cleaning and exploring.** Data scientists often spend most of their time here.")

    # ---------- meet the data
    c += slide("""
    # Meet the data: the Titanic

    - **April 15, 1912:** the RMS *Titanic* hit an iceberg and sank on its first voyage
    - About **2,224** people were aboard; more than **1,500 died**. There were not enough lifeboats.
    - Our dataset: **891 passengers** with what was recorded about them and whether they survived
      (the "training" half of the most famous beginner competition on Kaggle)
    - Records were rebuilt by historians from passenger lists, tickets and survivor accounts
    """, notes="Ask: if you were a data scientist in 1912 investigating the disaster, what would you want to know?")
    c += sub("""
    ### Data dictionary

    | Column | Meaning | Notes |
    |---|---|---|
    | `survived` | 0 = died, 1 = survived | **the target** |
    | `pclass` | ticket class: 1 = first, 2 = second, 3 = third | a proxy for wealth |
    | `sex`, `age` | sex; age in years | ages under 1 are fractions; many are estimates |
    | `sibsp` | number of siblings + spouses aboard | |
    | `parch` | number of parents + children aboard | |
    | `fare` | ticket price | British pounds in 1912 |
    | `embarked` | port: C = Cherbourg, Q = Queenstown, S = Southampton | |
    | `deck` | cabin deck letter (A–G) | mostly unknown |
    | `class`, `who`, `alive`, ... | extra columns **derived** from the ones above | duplicates of information |
    """)
    c += sub("""
    ### Before trusting the data, ask...

    - **Who is missing?** The ~900 **crew** members are not in this table at all.
      About 400 passengers are in Kaggle's separate test file.
    - **How accurate is it?** Ages were often estimated; some records conflict between sources.
    - **What wasn't recorded?** Where people were when the ship hit the iceberg; who could swim.
    - **What question can it answer?** Patterns of who survived, *among these 891 passengers*.
    """)

    c += slide("""
    ## Garbage in, garbage out

    A model trained on messy data learns messy patterns.

    | Problem | Example | Usual fix |
    |---|---|---|
    | **Missing values** | age left blank | drop the row, or fill with a typical value |
    | **Wrong type** | `"42"` stored as text | convert to a number |
    | **Duplicates** | the same passenger twice | check, then `drop_duplicates()` |
    | **Outliers** | age = 250 | check: typo or real? |
    | **Inconsistent labels** | `"male"`, `"Male"`, `"M"` | standardize |
    | **Redundant columns** | `survived` and `alive` say the same thing | drop one |
    """)

    c += code_slide("## Load and look", SETUP + """
    titanic = pd.read_csv("data/titanic.csv")
    titanic.head()
    """, kind="slide", notes="survived: 1 = yes. pclass: 1 = first class.")
    c += code_slide("### Types and non-null counts", """
    titanic.info()
    """, notes="891 rows. age has only 714 values, deck only 203. Check the dtypes: are numbers stored as numbers?")

    # ---------- missing values
    c += slide("# Step 1: missing values")
    c += code("""
    titanic.isna().sum()
    """)
    c += code_slide("### Where are the holes? A missing-value map", """
    plt.figure(figsize=(10, 4.5))
    sns.heatmap(titanic.isna().astype(int), cbar=False, cmap=["#e9e8e4", "#2a78d6"], yticklabels=False)
    plt.title("Blue = missing   (each row of pixels is one passenger)");
    """, notes="Deck is mostly blue. Age has scattered gaps. Embarked: 2 tiny gaps.")
    c += code_slide("### As a percentage, sorted", """
    missing = (titanic.isna().mean() * 100).sort_values(ascending=False)
    missing = missing[missing > 0]

    missing.plot.barh(color="#2a78d6")
    plt.xlabel("% of passengers missing this value")
    plt.title("Deck is mostly empty; age has big gaps");
    """)
    c += image_slide("### Why is it missing? It matters", "missing_kinds", missing_kinds(),
                     "Before fixing missing values, think about **why** they're missing.",
                     kind="subslide",
                     notes="Statisticians call these MCAR, MAR and MNAR. Titanic ages are likely 'related to other "
                           "columns' (3rd-class and those who died have more missing ages).")
    c += code_slide("### Check: is missing age related to class or survival?", """
    titanic.groupby("pclass")["age"].apply(lambda a: a.isna().mean()).round(2)
    """, notes="3rd class has far more missing ages. So missingness is NOT random here.")

    c += slide("""
    ## Decisions, decisions

    There is no automatic answer. You must **decide and explain**:
    """) + frag("""
    - `deck`: 77% missing → **drop the column**; there's too little left to trust
    """) + frag("""
    - `age`: 20% missing → **fill with the median** (the middle value; outliers don't pull it around)
    """) + frag("""
    - `embarked`: only 2 missing → **fill with the most common port** (the *mode*)
    """) + frag("""
    - `alive`, `class`, `who`, `adult_male`, `embark_town`, `alone` repeat other columns → **drop**
    """)
    c += code_slide("### Cleaning in code", """
    df = titanic.drop(columns=["deck", "alive", "class", "who", "adult_male", "embark_town", "alone"])
    print("rows that look like duplicates:", df.duplicated().sum())   # we keep them (see notes)

    df["age"] = df["age"].fillna(df["age"].median())
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

    df.isna().sum().sum()     # total missing values left
    """, notes="This version of the data has no names or ticket IDs, so two different 3rd-class men aged 'unknown' "
               "who paid the same fare look identical. They are real, different people: deleting them would distort "
               "the survival rates. Lesson: duplicated() finds candidates; YOU decide.")
    c += code_slide("### Every fix has a cost: what median-filling did to age", """
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
    axes[0].hist(titanic["age"].dropna(), bins=30, color="#2a78d6")
    axes[0].set_title("Before: only the 714 known ages")
    axes[1].hist(df["age"], bins=30, color="#eb6834")
    axes[1].set_title("After: 177 passengers all set to 28")
    for ax in axes:
        ax.set_xlabel("Age")
    """, notes="The tall spike is fake data we created. Fine for a first model, but it will distort "
               "age-based charts. Better methods exist (next slide).")
    c += code_slide("### *(Optional)* A smarter fill: median age **within each group**", """
    smart_age = titanic.groupby(["pclass", "sex"])["age"].transform("median")
    print(titanic.groupby(["pclass", "sex"])["age"].median())
    titanic["age"].fillna(smart_age).describe().round(1)
    """, notes="A 1st-class woman's missing age is filled with the median of 1st-class women, not everyone. "
               "This uses the 'related to other columns' idea from the missing-kinds slide.")

    # ---------- outliers
    c += image_slide("# Step 2: outliers. Reading a box plot", "boxplot_anatomy", boxplot_anatomy(),
                     "**IQR rule:** a value is a suspected outlier if it is more than **1.5 × IQR** "
                     "below Q1 or above Q3.",
                     notes="Box plots compress a whole distribution into 5 numbers + outliers.")
    c += sub("""
    ### Why multiply the IQR?

    “Far away” depends on **how spread out the data is**.

    | If most fares differ by about... | then a fare £30 above Q3 is... |
    |---|---|
    | £5 | very unusual |
    | £100 | perfectly normal |

    The **IQR** measures the spread of the middle 50%, so we use it as our ruler:

    | Fence | Formula | A value is suspicious if it is... |
    |---|---|---|
    | Lower | Q1 − 1.5 × IQR | below this |
    | Upper | Q3 + 1.5 × IQR | above this |

    > *The IQR is the size of the normal zone. We allow one and a half more of those on each side.*
    """, notes="Ask first: is £30 above Q3 a lot? (It depends on the spread.)")
    c += two_col("""
    ### But why 1.5?

    It is a **convention** chosen by statistician **John Tukey**, not a law.
    It balances two mistakes:

    - **too small:** flags many ordinary values
    - **too big:** misses unusual ones

    | Multiplier | Normal data flagged |
    |---|---|
    | 1 × IQR | 1 in 23: too strict |
    | **1.5 × IQR** | **1 in 140: balanced** |
    | 2 × IQR | 1 in 1,400: too loose |
    | 3 × IQR | “extreme” outliers only |
    """, "iqr_multiplier", iqr_multiplier(),
                 notes="Optional math: in a normal distribution Q3 is 0.674 sd above the mean and the IQR is 1.349 sd, "
                       "so Q3 + 1.5 × IQR = 0.674 + 1.5 × 1.349 = about 2.7 sd.")
    c += code_slide("### Fares: are the outliers mistakes?", """
    q1, q3 = df["fare"].quantile([0.25, 0.75])
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    print(f"Q1 = {q1:.1f}, Q3 = {q3:.1f}, IQR = {iqr:.1f}  →  outlier if fare > {upper:.1f}")
    print("outliers:", (df["fare"] > upper).sum(), " max fare:", df["fare"].max())
    """, notes="116 'outliers', but they are real first-class tickets. The £512 tickets were real luxury suites. "
               "Outlier ≠ error. Keep them. Only remove values you can show are impossible (age 250, negative fare).")
    c += code("""
    sns.boxplot(data=df, x="pclass", y="fare", color="#9ec5f4")
    plt.yscale("log")
    plt.xlabel("Ticket class"); plt.ylabel("Fare (log scale)")
    plt.title("Most 'outliers' are just first-class tickets");
    """)
    c += sub("""
    ### Check the rule by hand: Titanic fares

    Q1 = 7.9, Q3 = 31.0, so **IQR = 31.0 − 7.9 = 23.1**

    | Fence | Calculation | Result |
    |---|---|---|
    | Lower | 7.9 − 1.5 × 23.1 | **−£26.7**: no fare is negative, so no low outliers |
    | Upper | 31.0 + 1.5 × 23.1 | **£65.6**: 116 fares are above it |

    116 of 891 is **13%**, far more than the 0.7% we expect from bell-shaped data.
    """) + frag("""
    **Why so many?** Fares are **right-skewed**, not bell-shaped, so the rule flags many real 1st-class tickets.

    > The rule tells you **“look here”**, not “delete this”.
    """)

    # ---------- EDA
    c += slide("""
    # Exploratory Data Analysis (EDA)

    **Question: who survived the Titanic?**

    EDA = asking the data many small questions, mostly with charts. Work from simple to complex:

    | Level | Looks at | Tools |
    |---|---|---|
    | **Univariate** | one column at a time | `value_counts`, `describe`, histogram |
    | **Bivariate** | two columns together | `groupby`, `crosstab`, bar chart, scatter, box plot |
    | **Multivariate** | three or more | grouped bars, heatmaps, color/hue |
    """, notes="Univariate tells you what's there; bivariate is where the story starts.")
    c += code_slide("### Univariate: overall survival rate", """
    df["survived"].mean()      # mean of 0s and 1s = fraction who survived
    """, notes="Trick: the mean of a 0/1 column is the percentage of 1s. Used all session.")
    c += code("""
    df["pclass"].value_counts().sort_index()
    """)
    c += code_slide("### Bivariate: survival by sex", """
    sns.barplot(data=df, x="sex", y="survived", errorbar=None, color="#2a78d6")
    plt.ylabel("Survival rate")
    plt.title("Women were far more likely to survive");
    """)
    c += code_slide("### Bivariate: survival by ticket class", """
    sns.barplot(data=df, x="pclass", y="survived", errorbar=None, color="#2a78d6")
    plt.xlabel("Ticket class (1 = first)")
    plt.ylabel("Survival rate")
    plt.title("First class survived most");
    """)
    c += code_slide("### Multivariate: sex AND class with `crosstab`", """
    pd.crosstab(df["sex"], df["pclass"], values=df["survived"], aggfunc="mean").round(2)
    """, notes="Ask: a third-class woman vs a first-class man: who had better odds?")
    c += code("""
    sns.barplot(data=df, x="pclass", y="survived", hue="sex", errorbar=None, hue_order=["female", "male"])
    plt.xlabel("Ticket class"); plt.ylabel("Survival rate")
    plt.title("Sex mattered in every class; class mattered most for women");
    """)
    c += code_slide("### Turning a number into groups: `pd.cut`", """
    df["age_group"] = pd.cut(df["age"], bins=[0, 12, 18, 40, 60, 80],
                             labels=["child", "teen", "adult", "middle-aged", "senior"])
    df.groupby("age_group", observed=True)["survived"].agg(["mean", "count"]).round(2)
    """, notes="'Women and children first' shows in the data. Note many 'adults' are filled-in median ages, "
               "a side effect of our cleaning choice! Always look at the count next to a rate: small groups are noisy.")
    c += code_slide("### Distributions: age of survivors vs. non-survivors", """
    sns.histplot(data=titanic.dropna(subset=["age"]), x="age", hue="survived", bins=30,
                 multiple="layer", hue_order=[0, 1])
    plt.xlabel("Age (original data, no filled values)");
    """, notes="We use the original ages here so the median spike doesn't mislead us.")

    # ---------- correlation
    c += image_slide("# Correlation: do two numbers move together?", "correlation_gallery", correlation_gallery(),
                     """
                     The **correlation coefficient r** runs from **−1** (perfectly opposite) through **0** (no straight-line
                     relationship) to **+1** (perfectly together). It only measures **straight-line** patterns:
                     the last panel has a strong pattern but r ≈ 0.
                     """, notes="Rule of thumb: |r| > 0.7 strong, 0.3–0.7 moderate, < 0.3 weak. Always plot it too!")
    c += code_slide("### Correlation heatmap", """
    corr = df[["survived", "pclass", "age", "sibsp", "parch", "fare"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, center=0)
    plt.title("Correlation: -1 (opposite) to +1 (together)");
    """, notes="pclass vs survived is negative: bigger class number (3rd) → lower survival. "
               "Sex isn't here because it's text; Session 4 turns it into a number.")

    c += image_slide("## Correlation ≠ causation", "confounder", confounder(),
                     "A hidden cause that drives both variables is called a **confounding variable**.")
    c += frag("""
    **Titanic:** higher fare ↔ higher survival. Did *money* save people?
    Or were first-class cabins closer to the lifeboats? Were first-class passengers told sooner?
    The data alone **can't say**. Proving cause needs an *experiment* (like a medical trial).
    """)
    c += sub("""
    ### *(Optional)* Simpson's paradox

    UC Berkeley, 1973 graduate admissions:

    | | Applied | Admitted |
    |---|---|---|
    | Men | 8,442 | **44%** |
    | Women | 4,321 | **35%** |

    Looks like bias against women. But **department by department**, women were admitted
    at equal or higher rates. Women had mostly applied to the most competitive departments.

    **A trend in the whole group can reverse inside every subgroup.** Always slice your data.
    """)

    c += slide("""
    ## Recap

    - **Read the data dictionary** and ask who/what is missing before analysing
    - Messy data: **find** problems (`isna`, `duplicated`, IQR rule), then **decide and explain** fixes
    - Every fix has a cost (median fill → fake spike); outliers are not always errors
    - EDA: univariate → bivariate → multivariate, using `groupby`, `crosstab`, `pd.cut` + charts
    - The mean of a 0/1 column = a rate; always check group sizes
    - Correlation measures straight-line patterns only, and ≠ causation

    **Now:** `session2_lab.ipynb`: write 3 data-backed findings about who survived.
    """)
    return c


def lab():
    return [
        more("""
        # Session 2 Lab: Titanic
        The setup cell loads **and cleans** the data exactly as in class.
        """),
        code(SETUP + CLEAN + "\ndf.head()"),
        Task("How many ages were missing in the **original** `titanic` table before cleaning?",
             'titanic["age"].isna().sum()'),
        Task("What was the survival rate for each port of embarkation (`embarked`: C, Q, S)? "
             "Also show how many passengers boarded at each, using `.agg([\"mean\", \"count\"])`.",
             'df.groupby("embarked")["survived"].agg(["mean", "count"]).round(2)'),
        Task("Compare the survival rate of children (`age < 13`) with everyone else.",
             'is_child = df["age"] < 13\ndf.groupby(is_child)["survived"].mean().round(2)'),
        Task("Did people travelling **alone** (`sibsp == 0` and `parch == 0`) survive more or less?",
             'df["family_size"] = df["sibsp"] + df["parch"]\n'
             'df.groupby(df["family_size"] == 0)["survived"].mean().round(2)'),
        Task("Use the IQR rule to count outliers in `age` (original `titanic` data). Are they mistakes?",
             'q1, q3 = titanic["age"].quantile([0.25, 0.75])\niqr = q3 - q1\n'
             'outliers = titanic[(titanic["age"] < q1 - 1.5 * iqr) | (titanic["age"] > q3 + 1.5 * iqr)]\n'
             'print(len(outliers), "outliers; oldest:", titanic["age"].max())\n'
             '# They are real older passengers (up to 80), not errors.'),
        more("""
        ---
        ## Your findings
        Write **3 findings** about who survived. Each one needs **one chart** and **one sentence**
        that a non-data-scientist would understand.
        """),
        Task("**Finding 1**: chart", 'sns.barplot(data=df, x="pclass", y="survived", hue="sex", errorbar=None)\n'
             'plt.ylabel("Survival rate")\nplt.title("Class mattered, but sex mattered more");'),
        Task("**Finding 1**: sentence",
             "In every class women survived far more often than men; even third-class women (50%) "
             "beat first-class men (37%).", answer_is_text=True),
        Task("**Finding 2**: chart", 'df["family_size"] = df["sibsp"] + df["parch"]\n'
             'sns.barplot(data=df, x="family_size", y="survived", errorbar=None, color="#2a78d6")\n'
             'plt.ylabel("Survival rate")\nplt.title("Small families did best");'),
        Task("**Finding 2**: sentence",
             "Passengers with 1-3 family members aboard survived more often than those alone "
             "or in big families.", answer_is_text=True),
        Task("**Finding 3**: chart", 'sns.boxplot(data=df, x="survived", y="fare", color="#9ec5f4")\n'
             'plt.yscale("log")\nplt.title("Survivors paid higher fares");'),
        Task("**Finding 3**: sentence",
             "Survivors typically paid higher fares, but fare is tied to class, so we can't say money itself "
             "saved them (correlation ≠ causation).", answer_is_text=True),
    ]
