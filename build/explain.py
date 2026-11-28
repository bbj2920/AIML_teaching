"""Explanation slides for sessions 2-4: each result next to what it means.

E(anchor, title, see, means, careful)
  anchor   text found in exactly one code cell of the deck (or a list of them: outputs are stacked)
  the slide is inserted after the slide holding that code; make_course.py copies the real output onto it
"""
import base64
import html as _html
import re

from nbformat.v4 import new_markdown_cell


def E(anchor, title, see, means, careful, label="Careful"):
    return {"anchors": [anchor] if isinstance(anchor, str) else anchor, "title": title,
            "parts": [("What we see", see), ("What it means", means), (label, careful)]}


S2 = [
    E("titanic.info()", "Three columns have holes",
      "All 891 rows should be filled, but `age` has 714 values, `embarked` 889 and `deck` only 203. "
      "(`embark_town` repeats `embarked`.)",
      "Numbers are stored as numbers (`int64`, `float64`) and words as text (`str`), so no types need fixing.",
      "We must handle the holes before modeling. Most models refuse missing values.", "So what?"),
    E("titanic.isna().sum()\n", "Deck and age are the real problems",
      "Missing: 688 decks, 177 ages, 2 ports.",
      "The holes are very unequal, so one fix won't suit every column.",
      "A count alone can mislead. 177 missing out of 891 is serious; out of a million it would be tiny. "
      "So next we look at percentages."),
    E("titanic.isna().astype(int)", "The map shows where the holes are",
      "`deck` is mostly blue. `age` has thin gaps from top to bottom. Every other column looks full.",
      "Age gaps are spread through the table, not one broken block of rows.",
      "“Spread out” does not mean “random”. To know, we must compare groups (coming up)."),
    E("missing.plot.barh", "From “how many” to “how bad”",
      "About 77% of decks, 20% of ages and 0.2% of ports are missing.",
      "Deck: too little left to trust. Age: enough left to fill the gaps. Port: any sensible fill will do.",
      "The size of the hole helps us choose the fix: drop, fill, or ignore.", "So what?"),
    E('titanic.groupby("pclass")["age"].apply', "Age is not missing at random",
      "Missing ages: 14% in 1st class, 6% in 2nd, **28% in 3rd**.",
      "We know less about poorer passengers. Survival matters too (a separate check): 23% of those who died have no age, "
      "against 15% of survivors.",
      "Dropping every row with no age would remove mostly 3rd-class passengers and tilt our results."),
    E("rows that look like duplicates", "Clean, and we know what it cost",
      "111 rows look like duplicates. After filling, **0** values are missing.",
      "With no names in the table, two different people can look identical, so we keep all 891.",
      "`0` missing does not mean every value is real: 177 ages are our guess."),
    E("Before: only the 714 known ages", "The fill created a fake spike at 28",
      "Left: a smooth spread of ages. Right: a tall spike, because 177 people now share one age.",
      "The average barely moved (29.7 → 29.4), but the spread shrank (std 14.5 → 13.0).",
      "The data now looks more certain than it is. Use original ages for age charts."),
    E("smart_age = titanic", "A group median is a better guess",
      "Typical ages differ a lot: 40 for 1st-class men, 21.5 for 3rd-class women.",
      "Giving both of them 28 would be wrong. Group medians use what we already know about each person.",
      "It is still a guess. The spread (13.3) stays below the original 14.5."),
    E("upper = q3 + 1.5 * iqr", "116 “outliers”, but not mistakes",
      "The rule flags every fare above £65.6: 116 fares, up to £512.",
      "Half of all fares are between £7.9 and £31. A few people paid far more, so the data is right-skewed.",
      "The IQR rule says “look here”, not “delete this”. Is there a reason for them? Next slide."),
    E("Most 'outliers' are just first-class tickets", "Class explains the high fares",
      "The 1st-class box sits far above the others. Median fares: £60, £14 and £8.",
      "104 of the 116 outliers are 1st class: normal prices *for that group*.",
      "The axis is a **log scale**: each big step multiplies by 10. Gaps look smaller than they are."),
    E(['df["survived"].mean()      #', 'df["pclass"].value_counts().sort_index()'], "The big picture",
      "38% survived, so about 62% died. 491 of 891 passengers were in 3rd class.",
      "38% is our **reference line**: a group above it did better than average. "
      "And 62% is what you score by guessing “died” for everyone.",
      "The overall rate is pulled toward 3rd class, the biggest group."),
    E('sns.barplot(data=df, x="sex", y="survived"', "Women survived about 4 times as often",
      "74% of women survived, 19% of men. The average is 38%.",
      "Sex separates survivors very strongly. This fits “women and children first”.",
      "Does this hold in every class? One chart can hide a second cause. We check soon."),
    E("First class survived most", "Survival drops with each class",
      "63% in 1st class, 47% in 2nd, 24% in 3rd: steps down.",
      "Class is linked to survival, perhaps through cabin location or access to lifeboats.",
      "The chart shows the link, **not the reason**. Also, 3rd class had more men (347 of 491)."),
    E(["pd.crosstab(df[\"sex\"]", "Sex mattered in every class"], "Sex and class work together",
      "Women beat men in every class: 97% vs 37%, 92% vs 16%, 50% vs 14%.",
      "For women the big drop is 2nd → 3rd class. For men it is 1st → 2nd. "
      "A 3rd-class woman (50%) did better than a 1st-class man (37%).",
      "Two columns together tell a story that neither tells alone.", "So what?"),
    E('df["age_group"] = pd.cut', "Children did best, but check the counts",
      "Children 58%, seniors 23%, everyone else about 36–43%.",
      "“Children first” shows up, though less strongly than sex or class.",
      "Only 22 seniors: one person moves that rate by 4.5 points. And “adult” (602) holds all 177 filled ages."),
    E('titanic.dropna(subset=["age"]), x="age"', "Age alone is a weak clue",
      "The two shapes overlap almost everywhere. Both groups have a median age of 28.",
      "The clear exception is small children: 70% of those aged 5 or under survived.",
      "Bar height depends on how many people had that age. Compare the colors, not just the heights."),
    E("sns.heatmap(corr", "Reading the correlations",
      "With survival: class **−0.34**, fare **+0.26**, age only **−0.06**.",
      "A bigger class number (3rd) goes with lower survival. Class and fare (−0.55) carry much of the same information.",
      "Age looks useless here, yet small children did much better. r only sees straight lines."),
]

S3 = [
    E("print(tips.shape)", "What one row tells us",
      "244 rows and 7 columns. Row 0: a $16.99 bill with a $1.01 tip, table of 2, Sunday dinner.",
      "Each row is one **table**, not one person. We want to predict `tip` from the rest.",
      "That first tip is only 6% of the bill; row 4 left 15%. Tips vary, so no model will be perfect."),
    E(['tips["tip"].agg(["mean"', "tips[\"tip\"].quantile([0.25"], "The typical tip is about $3",
      "Mean $3.00, median $2.90. The middle half is between $2.00 and $3.56.",
      "The mean is a little above the median: a few large tips pull it up.",
      "The std of $1.38 says a typical tip is roughly $1.40 away from $3. The $10 tip is about 5 stds above the mean."),
    E('label=f"mean ', "The long tail is on the right",
      "Most tips are between $1 and $5, with a thin tail out to $10.",
      "The shape is **right-skewed**, so the mean line falls to the right of the median line.",
      "With skewed data, say “the median tip was $2.90”. It describes a normal table better.", "So what?"),
    E('y="tip", order=["Thur"', "Sunday looks best, but not by much",
      "Medians: Thu $2.31, Fri $3.00, Sat $2.75, Sun $3.15. Saturday has the biggest tip ($10).",
      "Sunday is a bit higher, but the boxes overlap a lot: the day tells us little about one tip.",
      "Friday has only 19 tables. And Sunday tips may be bigger just because the **bills** are bigger."),
    E(["""plt.xlabel("Total bill ($)")\nplt.ylabel("Tip ($)");""", 'tips["total_bill"].corr'],
      "Bigger bill, bigger tip",
      "The points rise from left to right. r = 0.68: moderately strong and positive.",
      "r² ≈ 0.46, so a line on the bill explains about 46% of the variation in tips.",
      "The points **fan out**: for big bills the tip is harder to predict."),
    E("try_line(slope=0.20, intercept=0)", "“20% of the bill” is too generous",
      "The line runs above most points. Average miss: **$1.14**.",
      "These customers tipped less than 20% on most bills, so this rule guesses too high.",
      "A lower average miss means a better line. Can you beat $1.14?", "So what?"),
    E("try_line(slope=0.10, intercept=1.0)", "A much better guess",
      "Average miss: **$0.75**, down from $1.14.",
      "“$1 plus 10% of the bill” goes through the middle of the points.",
      "We only tried two lines. The computer can find the best one exactly.", "So what?"),
    E("np.polyfit", "The best line: 92 cents plus 10.5%",
      "tip = 0.105 × bill + 0.920. Average miss $0.746, barely better than our $0.749 guess.",
      "**Slope:** each extra $1 of bill goes with about 10.5 cents more tip. A $40 bill → about $5.12.",
      "The intercept (92 cents for a $0 bill) only positions the line. No real table has a $0 bill."),
    E('print("X shape:"', "195 to learn from, 49 to be tested on",
      "X is (244, 1): a table with one column. y is (244,): a plain list.",
      "The model learns from 195 tables. The other 49 stay hidden until the final exam.",
      "49 is small: a different random split would give a somewhat different score."),
    E("the 'final exam'", "Some close, some far off",
      "The line is tip = 0.107 × bill + 0.925. First miss: 13 cents. Third miss: −$1.55.",
      "Negative miss = we guessed **too high**. That $24.55 table left just $2; we expected $3.55.",
      "The slope differs slightly from before (0.105) because the model saw only 195 tables."),
    E("plt.scatter(y_test, predictions", "Good in general, weaker for big tips",
      "Small tips sit near the dashed line. Real tips of about $5 were predicted anywhere from $3.63 to $6.08.",
      "Above the line = guessed too high; below = too low.",
      "The bill alone can't tell us who is generous. That information isn't in the data."),
    E("def score(y_true", "Off by about 62 cents",
      "MAE $0.62, RMSE $0.75, R² 0.545.",
      "Always guessing the average would miss by $1.05, so the bill cuts the error by about 40%. "
      "R²: we explain about 54% of the variation.",
      "RMSE is above MAE because large misses count extra."),
    E("X_all.head()", "Words became 0s and 1s",
      "`sex_Male` = 0 means female. Row 0 has `day_Sun` = 1: it was a Sunday.",
      "All three day columns at 0 means **Friday**, the category we dropped.",
      "7 columns became 8 (tip removed). More columns to learn, but still only 244 rows."),
    E('results[name] = score', "More features made it worse",
      "MAE: $0.621 (bill only) → $0.664 → $0.667. R² falls from 0.545 to 0.437.",
      "The extra columns add more noise than signal for this data.",
      "Simple won here, but this is one split of 49 tables. Cross-validation will check it."),
    E("full.coef_", "What each feature adds",
      "One more person: +18 cents. One more dollar: +9 cents. Thursday: −16 cents compared with Friday.",
      "Each number is the change when **only that feature** goes up by 1.",
      "Don't rank them by size: +$1 on a bill and “it is Thursday” aren't comparable steps. Bills vary by tens of dollars."),
    E("MAE per fold", "The first score was a bit lucky",
      "Bill only: average $0.757, but folds go from $0.58 to $1.00.",
      "Our $0.62 came from an easy split. About **$0.76** is the more honest estimate.",
      "Bill only still wins ($0.757 vs $0.790), but the gap is small next to the fold-to-fold wobble."),
    E("from numpy.polynomial import", "The wiggly curve memorized",
      "Test miss: flat line $1.06, straight line **$0.61**, degree 10 $1.88.",
      "Degree 10 is best on its training points ($0.48 miss) and worst on new ones: **overfitting**. "
      "The flat line ignores the bill: underfitting.",
      "Never choose a model by its training score.", "So what?"),
]

S4 = [
    E("DecisionBoundaryDisplay.from_estimator(model, X2", "Same data, three different maps",
      "k = 1: a jagged border with small islands around single flowers. k = 15: a smooth border. "
      "k = 100: virginica's region is gone.",
      "Small k copies the training data (overfits). Large k ignores the details (underfits). Good k is in between.",
      "Why does virginica vanish at k = 100? There are only 50 virginica, so in a 100-flower vote it can at "
      "best tie 50 to 50 with versicolor, and the tie goes to versicolor."),
    E('iris.groupby("species").mean()', "Petals differ most",
      "Petal length: 1.5, 4.3 and 5.6 cm. Petal width: 0.25, 1.3 and 2.0 cm.",
      "Setosa has tiny petals. Virginica has the largest, with versicolor in between.",
      "Averages hide overlap: sepal widths (3.4, 2.8, 3.0) are close. We need a chart to see whether groups mix."),
    E('sns.scatterplot(data=iris, x="petal_length", y="petal_width", hue="species", hue_order=order, s=60)\n',
      "One easy species, two that touch",
      "Setosa is a separate island. Versicolor and virginica meet around length 5, width 1.6.",
      "Any reasonable model will get setosa right. Mistakes will happen at that border.",
      "We can predict **where** a model will fail before training it.", "So what?"),
    E('plt.title("The 5 nearest neighbors vote")', "The vote: versicolor wins 4 to 1",
      "The star's five nearest flowers: 4 versicolor, 1 virginica.",
      "k-NN predicts **versicolor**. 4 of 5 votes is like being 80% confident.",
      "It sits on the border, so a different k could change the vote count. Far from the border, votes are unanimous."),
    E("knn = KNeighborsClassifier(n_neighbors=5)  #", "44 of 45 flowers correct",
      "Accuracy 0.978 = 44 right out of 45.",
      "Guessing would get about 33%, so the measurements really identify the species.",
      "With 45 test flowers, one flower is worth 2.2 points. Don't over-read small differences."),
    E('plt.title("Accuracy for each k")', "Almost any k works here",
      "Accuracy stays between 91% and 98%. The peak is k = 5, and the lowest scores include k = 28–30.",
      "Most bumps are just **one flower** changing. A very large k starts asking flowers too far away.",
      "k = 5 was chosen using the test set, so its 98% is slightly optimistic."),
    E("tree = DecisionTreeClassifier(max_depth=3, random_state=0)\n", "How to read this tree",
      "First question: petal width ≤ 0.7? Yes → all 35 setosa, a pure box.",
      "Then width ≤ 1.55 and petal length split the other two. Accuracy: 93.3% = 42 of 45.",
      "Two bottom boxes mix species, and one holds just 1 flower. Rules built on 1 flower are weak."),
    E("tree.feature_importances_, index=X.columns", "The tree only used petals",
      "Petal width 96%, petal length 4%, both sepal measurements 0%.",
      "Petal width did nearly all the separating, matching the scatter plot.",
      "0% does not mean sepals are useless. It means this tree didn't **need** them after using petals."),
    E("ConfusionMatrixDisplay.from_estimator(knn", "Exactly one mistake",
      "15 setosa and 15 versicolor are all correct. 14 of 15 virginica are.",
      "One virginica was called **versicolor**, right at the border we spotted earlier.",
      "Accuracy says how often we are wrong. The matrix says **how** we are wrong.", "So what?"),
    E("features.head()", "The table is ready for a model",
      "`sex_male` = 1 means a man. Row 1 has both ports at 0: that is Cherbourg.",
      "7 facts became 8 number columns, with nothing missing.",
      "`pclass` is a rank, not an amount. The model treats 3 as “more” than 1, which is fine because it is ordered."),
    E('print(f"k-NN (scaled)', "Scaling made the difference",
      "Scaled k-NN: 82.1%. **Without** scaling (a separate check): only 67.6%.",
      "Unscaled, distance is mostly about fare and age. Scaled, sex and class count too.",
      "82.1% vs the tree's 79.3% is just 5 passengers. Too close to name a winner from one split."),
    E(["cmap=\"Blues\", colorbar=False)\nplt.grid(False);\n@@titanic", "classification_report(y_test, tree"],
      "Great at deaths, poor at survivors",
      "Deaths: 104 of 110 found. Survivors: only 38 of 69 found (recall 0.55).",
      "When it says “survived”, it is right 86% of the time (38 of 44). But it **misses 31 survivors**.",
      "79% accuracy hid this weakness. It predicts “died” a lot because most people died."),
    E("plt.figure(figsize=(16, 6))", "What the tree discovered",
      "Question 1 is sex. Women: 74% survived. Men: 19%.",
      "Women in 1st/2nd class: 95%. Boys aged 3.5 or under: 87% (13 of 15). Other men: 36% in 1st class, 11% in 2nd/3rd.",
      "It rediscovered “women and children first”, with class. But the boys' rule rests on just 15 people."),
    E('plt.title("Deeper trees memorize the training data")', "Deeper is not really smarter",
      "Training accuracy climbs from 79% to 96%. Test accuracy wobbles between 76% and 82%.",
      "The gap grows from 4 points (depth 3) to 14 (depth 15): the extra depth mostly **memorizes**.",
      "Depth 15 scores 5 passengers better on this test set, but a simple tree is easier to explain and trust."),
    E("cv = cross_val_score(m, features, target, cv=5)", "All models beat the baseline",
      "Baseline 61.6%. The four models: 78.6%, 79.9%, 80.9% and 82.6%.",
      "Random forest is highest, but its ± 3.4% overlaps the others. We **can't** be sure it is best.",
      "Four very different models all land near 80%. Going further likely needs better features, not a fancier model.",
      "So what?"),
]

EXPLAIN = {2: S2, 3: S3, 4: S4}
BLUE = "ds-x1", "ds-x2", "ds-x3"


def _money(text):
    """A pair of bare dollar signs would be typeset as math; inside its own tag each one is safe."""
    return text.replace("$", "<span>&#36;</span>")


def _match(cells, anchor):
    anchor, _, which = anchor.partition("\n@@")
    hits = [i for i, c in enumerate(cells) if c.cell_type == "code" and anchor in c.source + "\n"]
    if which == "titanic":
        hits = [i for i in hits if 'display_labels=["died"' in cells[i].source]
    assert len(hits) == 1, f"anchor {anchor!r} matches {len(hits)} cells"
    return hits[0]


def insert(nb, n):
    """Add empty explanation slides (call before running the notebook)."""
    plan = {}
    for k, e in enumerate(EXPLAIN[n]):
        idx = [_match(nb.cells, a) for a in e["anchors"]]
        end = max(idx) + 1          # after everything that belongs to the same slide
        while end < len(nb.cells) and nb.cells[end].metadata.get("slideshow", {}).get("slide_type") not in ("slide", "subslide"):
            end += 1
        plan.setdefault(end, []).append((max(idx), k))
    out = []
    for i, cell in enumerate(list(nb.cells) + [None]):
        for _, k in sorted(plan.get(i, [])):
            x = new_markdown_cell(f"### {EXPLAIN[n][k]['title']}")
            x.metadata["slideshow"] = {"slide_type": "slide"}
            x.metadata["ds_explain"] = k
            out.append(x)
        if cell is not None:
            out.append(cell)
    nb.cells = out
    return nb


def fill(nb, n):
    """Copy the executed results onto the explanation slides (call after running)."""
    for cell in nb.cells:
        k = cell.metadata.get("ds_explain")
        if k is None:
            continue
        e = EXPLAIN[n][k]
        right, att = [], {}
        wide = False
        for a in e["anchors"]:
            text = ""
            images = []
            for o in nb.cells[_match(nb.cells, a)].outputs:
                if o.output_type == "stream":
                    text += o.text
                    continue
                data = o.get("data", {})
                if "image/png" in data:
                    images.append(data["image/png"].replace("\n", ""))
                elif 'class="dataframe"' in data.get("text/html", ""):
                    t = data["text/html"]
                    t = re.sub(r"\n\s*", "", t[t.index("<table"):t.index("</table>") + 8])
                    right.append(("html", t))
                    wide |= t[:t.index("</tr>")].count("<th>") > 7
                else:
                    text += data.get("text/plain", "")
            text = re.sub(r"np\.(?:float64|int64)\(([^)]*)\)", r"\1", text).strip("\n")
            text = re.sub(r"\n{2,}", "\n", text) if "precision" not in text else text
            if text:
                right.insert(0 if images else len(right), ("text", text))
            for png in images:
                name = f"result{len(att)}.png"
                att[name] = {"image/png": png}
                raw = base64.b64decode(png)
                w, h = int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")
                wide |= w / h > 2.15
                right.append(("img", name))
        body = "\n\n".join(
            f"![result](attachment:{v})" if kind == "img" else v if kind == "html"
            else f'<pre class="ds-result">{_html.escape(v)}</pre>' for kind, v in right)
        # every card is raw HTML holding markdown, so blank lines around the text matter
        cards = "\n".join(f'<div class="ds-card {c}">\n\n**{head}**\n\n{_money(txt)}\n\n</div>'
                          for c, (head, txt) in zip(BLUE, e["parts"]))
        small = " ds-two" if len(right) > 1 else ""
        if wide:
            cell.source = (f"### {e['title']}\n\n<div class=\"ds-xfig\">\n\n{body}\n\n</div>\n"
                           f'<div class="ds-xrow">\n{cards}\n</div>')
        else:
            cell.source = (f"### {e['title']}\n\n<div class=\"ds-explain{small}\">\n<div>\n{cards}\n</div>\n"
                           f'<div class="ds-xfig">\n\n{body}\n\n</div>\n</div>')
        if att:
            cell["attachments"] = att
    return nb
