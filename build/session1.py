"""Session 1 - What is Data Science? AI/ML in real life + getting to know your data (Penguins)."""
import examples as ex
from concepts import chart_guide, ml_types, penguin_tree, penguin_tree_map, table_anatomy, variable_types
from diagrams import ml_frame, nested, venn, workflow
from nb import (SEP, SETUP, Task, code, code_slide, frag, image_slide, more, note, section, slide, sub,
                title_slide, two_col)

TITLE = "Session 1: What is Data Science?"


def case(title, data_in, out, kind, fact, think, figure):
    left = f"""
    ### {title}

    | Step | In this example |
    |---|---|
    | **Data in** | {data_in} |
    | **Prediction out** | {out} |
    | **Type of ML** | **{kind}** |

    {fact}
    """
    name = "".join(ch for ch in title.lower() if ch.isalnum())[:24]
    return two_col(left, name, figure(), wide_left=False) + frag(f"> **Think:** {think}")


def slides():
    c = []
    c += title_slide(1, "What is Data Science?", "From everyday AI to your first look at real data",
                     ["Setting up your toolkit", "What data science, AI and ML actually are",
                      "AI & machine learning in real life", "What data looks like: rows, columns, types",
                      "Your first model (sneak peek!)", "Exploring the Palmer Penguins"], notes="Welcome. Ask: what do you already think data science is? Where have you heard 'AI' this week?\n\n"
               "Timing guide: setup 7 min, intro + AI/ML 35, data basics 10, sneak peek 8, pandas 25, lab 5-10. "
               "Slides marked (Optional) can be skipped.")

    # ---------- setup
    c += slide("""
    # Setting up your toolkit

    | Package | What it does |
    |---|---|
    | `pandas` | spreadsheets in Python: load, filter, summarize tables |
    | `numpy` | fast math on lists of numbers |
    | `matplotlib` | draws charts |
    | `seaborn` | nicer statistical charts with one line of code |
    | `scikit-learn` | the machine-learning models (imported as `sklearn`) |
    | `jupyterlab` | the notebook you are looking at |
    | `jupyterlab-rise` | turns a notebook into slides (**Alt + R**) |
    """)
    c += sub("""
    ### Install (once, in a terminal)

    ```bash
    # 1. make a separate environment for this course
    conda create -n ds python=3.12
    conda activate ds

    # 2. install the toolkit
    pip install pandas numpy matplotlib seaborn scikit-learn jupyterlab ipykernel jupyterlab-rise

    # 3. open JupyterLab in the course folder
    jupyter lab
    ```

    No conda? Install Python from python.org, then run only steps 2 and 3.
    """, notes="Ideally the student does this before class; use this slide to explain what each step does. "
               "An 'environment' is a separate box of packages, so different projects can't break each other.")
    c += code_slide("### Check that everything works", """
    import sys, importlib
    print("Python", sys.version.split()[0])
    for name in ["pandas", "numpy", "matplotlib", "seaborn", "sklearn"]:
        module = importlib.import_module(name)
        print(f"  {name:12s} {module.__version__}")
    """)
    c += sub("""
    ### Troubleshooting

    - **`ModuleNotFoundError: No module named 'pandas'`**
      You are using a different Python than the one you installed into.
      → In JupyterLab: *Kernel → Change Kernel…* and pick your course environment.
      → Or in a terminal: `conda activate ds`, then start `jupyter lab` again.
    - **`FileNotFoundError: data/penguins.csv`**: open the notebook from the course folder,
      next to the `data/` folder.
    - **No slideshow when you press Alt+R**: `jupyterlab-rise` is not installed in this environment.
    """)

    c += code_slide("### Setup: run this first, every session", SETUP)

    c += image_slide("## The Data Science Workflow", "workflow",
                     workflow({"Ask a question", "Get data", "Explore (EDA)"}),
                     "Every project (homework, Kaggle, or Netflix) follows these steps. "
                     "**Today: asking, getting data, and a first look.**",
                     notes="This diagram opens every session; the highlighted boxes are today's focus. "
                           "Real projects loop back: exploring often sends you back to get more data or re-ask the question.")
    c += sub("""
    ### What happens at each step

    | Step | Key question | Example (penguins) |
    |---|---|---|
    | **Ask** | What exactly do we want to know? | Can body measurements tell species apart? |
    | **Get data** | Where does the data come from? Is it trustworthy? | Scientists measured 344 penguins in Antarctica |
    | **Clean** | What's missing, wrong, or duplicated? | 2 penguins have no measurements |
    | **Explore** | What patterns do we see? | Gentoos are much heavier |
    | **Model** | Can a computer learn the pattern? | A decision tree predicts species |
    | **Evaluate** | How often is it right on *new* data? | ~95% correct on unseen penguins |
    | **Communicate** | How do we explain it to others? | One chart + one clear sentence |
    """)

    c += image_slide("## What is Data Science?", "venn", venn(),
                     "**Using data to answer questions and make decisions.** "
                     "It sits where math, coding and real-world knowledge meet.",
                     notes="Domain knowledge matters: a doctor knows which lab results are suspicious; "
                           "a coach knows which stats matter. Without it you can find patterns that are meaningless.")
    c += sub("""
    ### What do data scientists actually do?

    - **Sports:** which players to draft; which shots are most efficient (why the NBA shoots more 3-pointers now)
    - **Health:** which patients are at risk; does a new medicine work?
    - **Business:** what price to charge; which customers might cancel
    - **Science:** climate trends, gene data, telescope images
    - **Government:** where to build bus routes; predicting traffic and flooding
    """) + frag("""
    > Surveys of data scientists keep finding that **most of the time goes into getting and cleaning data**,
    > not building fancy models. That's why this course spends real time on it.
    """)

    c += image_slide("## AI vs. Machine Learning vs. Deep Learning", "nested", nested(),
                     "Data scientists use **machine learning** as one of their most powerful tools.",
                     notes="Old chess programs = AI without ML (hand-written rules). "
                           "Spam filter = ML. ChatGPT / Claude = deep learning.")

    c += image_slide("## How every ML system works", "ml_frame", ml_frame(),
                     "Nobody writes the rules by hand. **The model learns them from examples.**",
                     notes="Spam example: writing rules ('contains FREE!!!') fails fast. "
                           "Instead show the model 1,000,000 emails labeled spam / not spam.")
    c += sub("""
    ### Rules vs. learning: the spam filter

    | Traditional programming | Machine learning |
    |---|---|
    | A human writes: *if the email contains "FREE MONEY" → spam* | Show the computer 1 million emails already labeled spam / not spam |
    | Spammers write "FR3E M0NEY" → the rule breaks | The model finds thousands of subtle clues by itself |
    | Rules → answers | **Data + answers → rules** |
    """)

    # ---------- AI/ML in real life
    c += section("Part 2", "AI & ML in real life", """
    You use machine learning **dozens of times a day**.

    For each example, ask the same three questions:
    1. What **data goes in**?
    2. What **prediction comes out**?
    3. What **type** of ML problem is it?
    """, notes="Go fast through the cases: about 1.5 minutes each. Let the student answer 'Think' before clicking.")

    c += case("YouTube, TikTok & Spotify recommendations",
              "what you watched, liked, skipped, how long you stayed", "a ranked list of what to show you next",
              "Recommendation",
              "Most of what people watch on YouTube is picked by its recommendation system, not by search.",
              "Why does your feed change after you watch just a few videos on a new topic?", ex.recommendations)
    c += case("Gmail spam filter",
              "email text, sender, links, what other users marked as spam", "spam or not spam",
              "Classification",
              "Google says Gmail's filters block more than 99.9% of spam, phishing and malware.",
              "Spammers keep changing their tricks. Why is learning from data better than fixed rules?", ex.spam_words)
    c += case("Face ID",
              "a 3D depth map of your face from the phone's camera", "is this the owner? yes / no",
              "Classification (deep learning)",
              "Apple says the chance a random stranger could unlock your phone is about 1 in 1,000,000.",
              "Why does it still work when you wear glasses or grow a beard?", ex.face_id)
    c += case("Google Maps arrival time",
              "live speeds from phones on the road, historical traffic for that hour",
              "your arrival time (a number)", "Regression",
              "Google worked with DeepMind on a neural network that made these estimates noticeably more accurate.",
              "Why would 'Friday 5 pm' traffic data matter more than the speed limit?", ex.maps_eta)
    c += case("Credit card fraud alerts",
              "amount, store, location, time, your usual spending", "how likely is this purchase to be fraud?",
              "Anomaly detection / classification",
              "That text, *'Did you just spend $900 in another country?'*, comes from a model that knows your normal pattern.",
              "What would make one of YOUR purchases look suspicious?", ex.fraud)
    c += case("Medical imaging",
              "photos of the back of the eye, X-rays, skin images", "signs of disease: yes / no / how severe",
              "Classification (computer vision)",
              "In 2018 the FDA authorized IDx-DR, the first AI system allowed to diagnose diabetic eye disease without a doctor reading the image.",
              "Should the AI decide, or help the doctor decide? Why?", ex.medical)
    c += case("Weather forecasting",
              "decades of past weather measurements around the globe", "temperature, wind and rain for the next 10 days",
              "Regression (deep learning)",
              "DeepMind's GraphCast (2023) makes a 10-day forecast in under a minute, and beat the leading traditional system on about 90% of the measures tested.",
              "Traditional forecasts run physics equations on supercomputers. What does the ML model learn instead?", ex.weather)
    c += case("Self-driving cars (Waymo)",
              "cameras, lidar, radar: hundreds of readings per second", "where is every car / person going? steer, brake or go",
              "Many models working together",
              "Waymo runs fully driverless taxis in several US cities. Nobody sits in the driver's seat.",
              "Why is a mistake here much more serious than a bad song recommendation?", ex.self_driving)
    c += case("ChatGPT & Claude",
              "a huge amount of text from books and the web", "the most likely **next word**, again and again",
              "Generative AI (large language model)",
              "It writes an answer one word-piece at a time, each time predicting what should come next.",
              "If it only predicts likely words, can it be confidently wrong?", ex.chatgpt)
    c += case("Phone keyboard & autocorrect",
              "what you have typed so far, what millions of people type", "the next word / the word you meant",
              "Language model (small)",
              "The same idea as ChatGPT, just much smaller and running on your phone.",
              "Why does your phone start suggesting your friends' names?", ex.autocorrect)

    c += sub("""
    ### The main types of ML problems

    | Type | The question it answers | Example |
    |---|---|---|
    | **Classification** | Which group? | spam / not spam, which penguin species |
    | **Regression** | How much? | arrival time, house price, tomorrow's temperature |
    | **Recommendation** | What will you like? | YouTube, Spotify, Amazon |
    | **Anomaly detection** | Is this unusual? | credit card fraud |
    | **Clustering** | What natural groups exist? | types of customers, music genres |
    | **Generative** | Create something new | ChatGPT, image generators |

    We will build a **classification** and a **regression** model ourselves in this course.
    """)
    c += image_slide("### Three ways a machine can learn", "ml_types", ml_types(),
                     "This course focuses on **supervised learning**: learning from examples that include the right answer.",
                     kind="subslide",
                     notes="Supervised: most business ML. Unsupervised: finding customer segments. "
                           "Reinforcement: AlphaGo learned Go by playing millions of games against itself.")

    c += slide("""
    ## Activity: Spot the ML

    Fill in **data in → prediction out → type** for each:

    | System | Data in | Prediction out | Type |
    |---|---|---|---|
    | Amazon "customers also bought" | ? | ? | ? |
    | Duolingo choosing your next exercise | ? | ? | ? |
    | Uber surge pricing | ? | ? | ? |
    | Instagram removing harmful posts | ? | ? | ? |
    """, notes="Give ~4 minutes. Accept reasonable answers; there is no single right one.")
    c += sub("""
    ### Possible answers

    | System | Data in | Prediction out | Type |
    |---|---|---|---|
    | Amazon | what you and similar shoppers bought | products you are likely to buy | Recommendation |
    | Duolingo | your past right / wrong answers | the chance you'll get each exercise right | Classification |
    | Uber | ride requests, drivers nearby, time, events | demand in the next few minutes | Regression (forecasting) |
    | Instagram | image, caption, comments | harmful or OK | Classification |
    """)

    c += two_col("""
    ## When ML goes wrong

    **Biased face recognition.** The 2018 *Gender Shades* study tested commercial systems that guess
    a person's gender from a photo. They were wrong for darker-skinned women up to **35%** of the time,
    versus under **1%** for lighter-skinned men.

    Why? The photos used to train them were mostly of lighter-skinned men.
    """, "gender_shades", ex.gender_shades(), kind="slide", wide_left=True) + frag("""
    - **Confident nonsense.** In 2023, lawyers in New York were fined after filing a court brief
      with cases ChatGPT had **made up**. A language model predicts *likely* words, not *true* ones.
    """) + frag("""
    > **Takeaway: a model is only as good as its data.** Checking the data is the data scientist's job.
    """)

    # ---------- what data looks like
    c += slide("""
    # What does data look like?

    | | **Structured** data | **Unstructured** data |
    |---|---|---|
    | Looks like | a table: rows and columns | text, images, audio, video |
    | Examples | spreadsheets, sports stats, store sales | emails, photos, TikToks, voice memos |
    | Tools | pandas, SQL, scikit-learn | deep learning (often turned *into* a table first) |

    Most everyday data science, and this whole course, uses **structured (tabular) data**.
    """, notes="Even images become tables of numbers: a 100×100 photo is 10,000 pixel columns.")
    c += sub("""
    ### Where does data come from?

    | Source | Example | Watch out for |
    |---|---|---|
    | **Sensors** | fitness trackers, weather stations, car lidar | broken sensors, gaps |
    | **Surveys / forms** | census, school surveys | people skip or lie on questions |
    | **Transactions / logs** | purchases, clicks, app usage | huge size; bots |
    | **Scientists & experiments** | the penguin data we'll use today | small samples |
    | **Public datasets** | Kaggle, data.gov, Our World in Data | how was it collected? |

    **Always ask: who collected this, how, and why?**
    """)
    c += image_slide("## Anatomy of a dataset", "table_anatomy", table_anatomy(),
                     notes="Point at each label. Ask: if we wanted to predict body mass instead, "
                           "what would the target be? (body_mass_g, and species becomes a feature).")
    c += image_slide("### Kinds of variables", "variable_types", variable_types(),
                     "The type decides what you can do: you can *average* body mass, "
                     "but you can't average islands. You *count* them instead.", kind="subslide",
                     notes="Trick question: ticket class is stored as 1, 2, 3. Is it numeric? It's really ordinal: "
                           "'2nd class' is not 'twice' 1st class.")
    c += sub("""
    ### Tidy data: the shape every tool expects

    1. Each **variable** is a **column**
    2. Each **observation** is a **row**
    3. Each **value** is a single **cell**

    | ✗ Messy | ✓ Tidy |
    |---|---|
    | one column per year: `2022`, `2023`, `2024` | one `year` column and one `value` column |
    | `"3750 g, male"` in one cell | `body_mass_g` = 3750, `sex` = male |
    """)

    # ---------- meet the data
    c += slide("""
    # Meet the data: Palmer Penguins

    - **Who:** Dr. Kristen Gorman and the Palmer Station Long-Term Ecological Research program
    - **Where:** three islands near Palmer Station, Antarctica: *Biscoe*, *Dream*, *Torgersen*
    - **When:** 2007–2009 field seasons
    - **What:** body measurements of **344 adult penguins** from **3 species**: *Adelie*, *Chinstrap*, *Gentoo*
    - **Why it's famous:** released in 2020 as a friendly, modern dataset for teaching data science
    """, notes="Scientists study these penguins to track how a warming Antarctic affects them.")
    c += sub("""
    ### Data dictionary: what each column means

    | Column | Meaning | Type | Unit |
    |---|---|---|---|
    | `species` | Adelie, Chinstrap or Gentoo | categorical | |
    | `island` | island where the penguin was measured | categorical | |
    | `bill_length_mm` | length of the beak, from tip to head | numeric | millimeters |
    | `bill_depth_mm` | height of the beak, top to bottom | numeric | millimeters |
    | `flipper_length_mm` | length of the wing ("flipper") | numeric | millimeters |
    | `body_mass_g` | weight | numeric | grams |
    | `sex` | MALE or FEMALE | categorical | |

    **A data dictionary is the first thing to look for** with any new dataset.
    """)
    c += sub("""
    ### Before trusting the data, ask...

    - **Is anything missing?** Yes: 2 penguins have no measurements, 11 have no recorded sex.
    - **Is it a fair sample?** Only 3 islands, 3 years. Penguins elsewhere may differ.
    - **Could there be measurement errors?** Measuring a wriggling penguin is hard!
    - **What can't it tell us?** Diet, age, health: none of that was recorded.
    """)

    # ---------- sneak peek
    c += slide("""
    # Sneak peek: your first ML model

    Can a computer learn to tell the three species apart from their measurements?

    We'll use **scikit-learn**, Python's most popular machine-learning library
    (full tour in Session 3).
    """, notes="Don't explain every line yet; the point is 'wow, 6 lines'. Each piece is unpacked in Sessions 3-4.")
    c += code("""
    from sklearn.tree import DecisionTreeClassifier

    penguins = pd.read_csv("data/penguins.csv").dropna()
    X = penguins[["bill_length_mm", "bill_depth_mm", "flipper_length_mm"]]   # features: what we know
    y = penguins["species"]                                                  # target: what we predict

    model = DecisionTreeClassifier(max_depth=3, random_state=0)   # 1. choose a model
    model.fit(X, y)                                                 # 2. learn from examples
    """)
    c += image_slide("""
    ### What is a `DecisionTreeClassifier`?

    A **decision tree** is a flowchart of **yes/no questions**, like a game of *20 Questions*.
    **Classifier** means its answer is a **category** (here: a species). This is the exact tree `model.fit` just built:
    """, "penguin_tree", penguin_tree(), kind="subslide",
                     notes="Trace one path with a finger: short flippers, short bill -> Adelie. "
                           "Nobody typed these numbers in: fit() found 206.5, 43.35, 17.65... from the data. "
                           "'133 of 134' = how pure each answer box is; the tree gets 97% of the training penguins right.")
    c += two_col("""
    ### How does `.fit()` pick the questions?

    1. Try **every feature** and **every cut point**
       (flipper ≤ 200? ≤ 206.5? ...)
    2. Keep the question that **best separates the species**
       (the "purest" groups)
    3. **Repeat** inside each group
    4. **Stop** after `max_depth=3` questions: learn the
       big pattern, don't memorize single penguins

    > Each question = one straight **cut** through the data.
    """, "penguin_tree_map", penguin_tree_map(), kind="subslide",
                 notes="Question 1 is the vertical line, question 2 the dashed one. Everything in the shaded box is Gentoo. "
                       "Depth and overfitting come back in Session 4.")
    c += code_slide("### A mystery penguin shows up...", """
    mystery = pd.DataFrame({"bill_length_mm": [47.5], "bill_depth_mm": [14.8], "flipper_length_mm": [215]})
    model.predict(mystery)                                          # 3. predict
    """)
    c += image_slide("### Why Gentoo? Follow the mystery penguin down the tree", "penguin_tree_path",
                     penguin_tree(follow_mystery=True),
                     "Two questions and it's done: **all 118** training penguins that landed in that box were Gentoo.",
                     kind="subslide")
    c += frag("The model learned the rules itself. **How does it know?** Let's look at the data and find out.")

    # ---------- pandas tour
    c += slide("""
    # Exploring data with pandas

    A **DataFrame** is a table. Each column is a **Series** (one list of values with a name).

    | Piece | What it is | Example |
    |---|---|---|
    | `df` | the whole table | 344 rows × 7 columns |
    | `df["island"]` | one column → a **Series** | 344 island names |
    | `df[["island", "sex"]]` | several columns → a **DataFrame** | 344 rows × 2 columns |
    | `df.index` | the row labels | 0, 1, 2, … 343 |
    """)
    c += code("""
    df = pd.read_csv("data/penguins.csv")
    df.head()
    """)
    c += code_slide("### How big is it? `shape`", """
    df.shape          # (rows, columns)
    """)
    c += code_slide("### What's in each column? `info()`", """
    df.info()
    """, notes="Point out the non-null counts: some values are missing. Session 2 is all about this. "
               "float64 = decimal numbers; str/object = text.")
    c += code_slide("### How many are missing?", """
    df.isna().sum()
    """)
    c += code_slide("### Quick statistics: `describe()`", """
    df.describe().round(1)
    """, notes="count, mean, std (spread), min, 25%/50%/75% (quartiles), max. "
               "Ask: what's the heaviest penguin? The average flipper length?")
    c += code("""
    df.describe(include="object")     # text columns: how many unique values, most common one
    """)
    c += code_slide("### Counting categories: `value_counts()`", """
    df["species"].value_counts()
    """)
    c += code("""
    df["island"].value_counts(normalize=True).round(2)     # as fractions instead of counts
    """)
    c += code_slide("### A column is a Series", """
    mass = df["body_mass_g"]
    print(type(mass))
    print("mean:", mass.mean(), " max:", mass.max(), " unique species:", df["species"].nunique())
    """)
    c += code_slide("### Selecting columns", """
    df[["species", "island", "body_mass_g"]].head()
    """)
    c += code_slide("### Filtering rows: only the Gentoo penguins", """
    gentoo = df[df["species"] == "Gentoo"]
    print(len(gentoo), "Gentoo penguins")
    gentoo.head()
    """, notes="df['species'] == 'Gentoo' makes a True/False column; using it inside df[...] keeps the True rows.")
    c += code_slide("### Two conditions: heavy penguins on Biscoe island", """
    df[(df["island"] == "Biscoe") & (df["body_mass_g"] > 5500)]
    """, notes="& means AND, | means OR. Each condition needs its own parentheses.")
    c += code_slide("### Sorting: the 5 heaviest penguins", """
    df.sort_values("body_mass_g", ascending=False).head()
    """)
    c += code_slide("### Making a new column", """
    df["body_mass_kg"] = df["body_mass_g"] / 1000
    df["bill_ratio"] = df["bill_length_mm"] / df["bill_depth_mm"]     # long & thin vs short & deep
    df[["species", "body_mass_kg", "bill_ratio"]].head()
    """, notes="Creating new columns from old ones is called feature engineering. "
               "bill_ratio turns out to separate species really well.")

    c += slide("""
    # Summarizing groups: `groupby`

    **Split** the table by a column → **apply** a calculation to each piece → **combine** the results.

    `df.groupby("species")["flipper_length_mm"].mean()`
    → *"for each species, the average flipper length"*
    """)
    c += code("""
    df.groupby("species")["flipper_length_mm"].mean().round(1)
    """)
    c += code_slide("### Several numbers at once", """
    df.groupby("species")[["bill_length_mm", "bill_depth_mm", "body_mass_g"]].mean().round(1)
    """, notes="Ask: which numbers look the most different between species? That's what the model uses.")
    c += code_slide("### Several statistics at once: `agg`", """
    df.groupby("species")["body_mass_g"].agg(["count", "mean", "min", "max"]).round(0)
    """)

    c += image_slide("# Choosing the right chart", "chart_guide", chart_guide(),
                     "Start from **the question**, then pick the chart.",
                     notes="These four chart types cover most of what you need in EDA.")
    SPECIES = 'order = ["Adelie", "Chinstrap", "Gentoo"]   # same order and colors on every chart' + SEP
    c += code_slide("### Histogram: how is body mass spread out?", SPECIES + """
    sns.histplot(data=df, x="body_mass_g", hue="species", hue_order=order, multiple="stack", bins=25)
    plt.xlabel("Body mass (g)")
    plt.title("Gentoo penguins are the heaviest");
    """, kind="subslide")
    c += code_slide("### Why the model works: bills tell species apart", SPECIES + """
    sns.scatterplot(data=df, x="bill_length_mm", y="bill_depth_mm", hue="species", hue_order=order, s=60)
    plt.scatter([47.5], [14.8], marker="*", s=500, color="black", label="mystery penguin")
    plt.xlabel("Bill length (mm)")
    plt.ylabel("Bill depth (mm)")
    plt.legend(loc="lower left", fontsize=11);
    """, notes="The three species form three clouds. The model learned where the boundaries are. "
               "The mystery star sits right in the Gentoo cloud.")
    c += code_slide("### *(Optional)* Every pair of measurements at once: `pairplot`", SPECIES + """
    sns.pairplot(df.drop(columns=["body_mass_kg", "bill_ratio"]), hue="species", hue_order=order,
                 height=2.2, plot_kws={"s": 20});
    """, notes="Diagonal = distribution of each column; off-diagonal = scatter of each pair. "
               "Great first look at any new numeric dataset.")

    c += slide("""
    ## Asking good questions

    The **Ask** step is a skill. Turn vague curiosity into something data can answer:

    | Vague | Specific & answerable |
    |---|---|
    | "Are penguins different?" | "Are Gentoo penguins heavier than Adelie penguins, on average?" |
    | "Is the island important?" | "Does the mix of species differ between the three islands?" |
    | "Can we predict penguins?" | "Can bill and flipper measurements predict species with >90% accuracy?" |

    A good question names **the data**, **the comparison**, and **how you'll know the answer**.
    """)

    c += slide("""
    ## Recap

    - Data science = **questions + data + code** → answers, following a 7-step workflow
    - ML models **learn patterns from examples** and are everywhere in your day
    - Data = rows (observations) × columns (features); numeric vs categorical; tidy
    - A model is **only as good as its data**: always read the data dictionary and ask how it was collected
    - pandas: `read_csv`, `head`, `shape`, `info`, `describe`, `value_counts`,
      filtering, `sort_values`, new columns, `groupby`

    **Now:** `session1_lab.ipynb`

    **Exit ticket:** name one ML system you used today. What data goes in, and what prediction comes out?
    """)
    return c


def lab():
    return [
        more("""
        # Session 1 Lab: Penguins
        Answer each question with code. Tasks 1-3 in class; tasks 4-6 are homework.
        """),
        code(SETUP + '\ndf = pd.read_csv("data/penguins.csv")\ndf.head()'),
        Task("How many penguins live on each island?",
             'df["island"].value_counts()'),
        Task("Which island has the **heaviest** penguins on average? (Hint: `groupby` then `sort_values`.)",
             'df.groupby("island")["body_mass_g"].mean().sort_values(ascending=False)'),
        Task("Find all penguins with flippers longer than **220 mm**. Which species are they?",
             'long = df[df["flipper_length_mm"] > 220]\nlong["species"].value_counts()'),
        Task("**Homework.** Within each species, are males or females heavier? "
             "(Hint: you can `groupby` two columns: `[\"species\", \"sex\"]`.)",
             'df.groupby(["species", "sex"])["body_mass_g"].mean().round(0)'),
        Task("**Homework.** Which species lives on which island? Make a table with `pd.crosstab(df[\"island\"], df[\"species\"])`. "
             "What do you notice?",
             'pd.crosstab(df["island"], df["species"])\n'
             '# Gentoo only on Biscoe, Chinstrap only on Dream, Adelie on all three'),
        Task("**Homework.** Make a scatter plot of `flipper_length_mm` vs. `body_mass_g`, colored by species. "
             "Give it a title that states what you notice.",
             'order = ["Adelie", "Chinstrap", "Gentoo"]\n'
             'sns.scatterplot(data=df, x="flipper_length_mm", y="body_mass_g", hue="species", hue_order=order)\n'
             'plt.xlabel("Flipper length (mm)")\nplt.ylabel("Body mass (g)")\n'
             'plt.title("Longer flippers go with heavier penguins");'),
        Task("**Exit ticket.** Name one ML system you used today. What data goes in, and what prediction comes out?",
             "Spotify's Discover Weekly: my listening history goes in; a list of songs I'll probably like comes out "
             "(recommendation).", answer_is_text=True),
    ]
