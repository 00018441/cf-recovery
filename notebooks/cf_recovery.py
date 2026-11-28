# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Predicting whether a Codeforces contestant solves a problem after a rejected submission
#
# **Machine Learning and Data Analytics, CW1. Student ID: 00018441**
#
# **Question.** During a live Codeforces round a contestant submits a solution and it is rejected.
# Using only what is known at that moment, how likely is it that they will get the same problem accepted
# before the round ends?
#
# **Task type.** Supervised binary classification. One row is one rejected submission on a problem the
# contestant has not solved yet. The target is 1 if the contestant later solves that problem in the same round.
#
# **Data.** 45 rated Div. 2 rounds held between October 2025 and October 2026, downloaded from the official
# Codeforces API (https://codeforces.com/apiHelp) by `src/fetch_data.py` and stored as four tables in `data/raw/`.

# %%
import hashlib
import json
import pickle
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
N_JOBS = -1  # use all CPU cores
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.autolayout"] = True  # fit the labels of every figure

ROOT = Path.cwd().parent  # the notebook must run from notebooks/
# input
RAW = ROOT / "data" / "raw"
# output
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"

for folder in (PROCESSED, MODELS):
    folder.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Load the data
#
# The dataset is four tables:
#
# | Table | One row is | Key |
# |---|---|---|
# | `contests.csv` | a round | `contest_id` |
# | `problems.csv` | a problem of a round | `contest_id`, `problem_index` |
# | `rating_changes.csv.gz` | a rated participant in a round | `contest_id`, `user_id` |
# | `submissions.csv.gz` | a submission made during a live round | `submission_id` |
#
# `user_id` is an integer that replaces the Codeforces handle.

# %%
manifest = json.loads((RAW / "manifest.json").read_text())
for file_name, info in manifest["files"].items():
    digest = hashlib.sha256((RAW / file_name).read_bytes()).hexdigest()
    assert digest == info["sha256"], f"{file_name} did not match the original"
print("checksums match the manifest | fetched at", manifest["fetched_at_utc"])
print("rounds skipped by the download script:", manifest["skipped_rounds"])

contests = pd.read_csv(RAW / "contests.csv")
problems = pd.read_csv(RAW / "problems.csv")
ratings = pd.read_csv(RAW / "rating_changes.csv.gz")
submissions = pd.read_csv(RAW / "submissions.csv.gz")

tables = {
    "contests": contests,
    "problems": problems,
    "rating_changes": ratings,
    "submissions": submissions,
}

# %%
for name, t in tables.items():
    print(
        f"\n{name}: {t.shape[0]:,} rows x {t.shape[1]} columns, "
        f"{t.isna().sum().sum()} missing cells, {t.duplicated().sum()} duplicate rows"
    )
    display(t.head(3))
    print(t.dtypes.astype(str).to_dict())

# %% [markdown]
# ### 1.1 Keys and joins
#
# Before joining, each key is checked for uniqueness, because a duplicated key in the table being joined on
# silently multiplies rows. A left join keeps every submission, so the row count must not change.

# %%
assert contests.contest_id.is_unique
assert not problems.duplicated(["contest_id", "problem_index"]).any()
assert not ratings.duplicated(["contest_id", "user_id"]).any()
assert submissions.submission_id.is_unique

# Number the rounds 1..45 in the order they were held.
contests = contests.sort_values("start_time").reset_index(drop=True)
contests["round_no"] = np.arange(1, len(contests) + 1)
contests["start_date"] = pd.to_datetime(contests.start_time, unit="s").dt.date
contests["duration_min"] = contests.duration_s / 60

# Position of a problem inside its round: 0...1 (easiest to hardest).
problems = problems.sort_values(["contest_id", "problem_index"]).reset_index(drop=True)
in_round = problems.groupby("contest_id").problem_index
problems["problem_position"] = in_round.cumcount() / (in_round.transform("size") - 1)

df = (
    submissions.merge(
        contests[["contest_id", "round_no", "start_time", "duration_s"]],
        on="contest_id",
        how="left",
        indicator="in_contests",
    )
    .merge(
        problems.rename(columns={"points": "problem_points"})[
            ["contest_id", "problem_index", "problem_points", "problem_position"]
        ],
        on=["contest_id", "problem_index"],
        how="left",
        indicator="in_problems",
    )
    .merge(
        ratings,
        on=["contest_id", "user_id"],
        how="left",
        indicator="in_ratings",
    )
)
assert len(df) == len(submissions), "a join changed the number of rows"

# get the share of submissions that found a partner row in each table.
indicators = ["in_contests", "in_problems", "in_ratings"]
df[indicators] = df[indicators] == "both"
coverage = df.groupby("participant_type")[indicators].mean()
coverage["rows"] = df.participant_type.value_counts()
display(coverage)
df = df.drop(columns=indicators)

# %% [markdown]
# **Interpreting the join result.** Every submission finds its round and its problem. Every submission by an
# official `CONTESTANT` finds a rating row, and no `OUT_OF_COMPETITION` submission does: those participants
# took part live but were not rated in that round, so their rating is absent and it is not a join error.

# %% [markdown]
# ## 2. Exploratory analysis of the raw data
#
# This section describes the data before any cleaning happened. Its purpose is to find out what the
# columns contain, how they are distributed and which values are suspicious.
#
# ### 2.1 Summary statistics
#
# For numeric columns the table gives central tendency (mean, median), spread (variance, standard deviation,
# quartiles) and skewness.


# %%
def describe_numeric(frame):
    out = frame.describe().T
    out["variance"] = frame.var()
    out["skew"] = frame.skew()
    out["missing %"] = frame.isna().mean() * 100
    out["zero %"] = (frame == 0).mean() * 100
    return out[
        [
            "count",
            "mean",
            "50%",
            "std",
            "variance",
            "min",
            "25%",
            "75%",
            "max",
            "skew",
            "missing %",
            "zero %",
        ]
    ]


print("submissions (numeric columns)")
display(
    describe_numeric(
        submissions[["relative_time_s", "passed_test_count", "time_ms", "memory_bytes"]]
    )
)
print("rating_changes")
display(describe_numeric(ratings[["rank", "old_rating", "new_rating"]]))
print("problems and contests")
display(describe_numeric(problems[["points", "rating"]]))
display(describe_numeric(contests[["duration_min"]]))

# %%
# Categorical columns: number of distinct values, the mode and its share.
categorical_summary = pd.DataFrame(
    {
        col: {
            "distinct": submissions[col].nunique(),
            "mode": submissions[col].mode()[0],
            "mode share %": submissions[col].value_counts(normalize=True).iloc[0] * 100,
        }
        for col in [
            "participant_type",
            "problem_index",
            "verdict",
            "testset",
            "language",
        ]
    }
).T
display(categorical_summary)

# %% [markdown]
# **What the statistics show.**
# - `memory_bytes` is 0 for most rows and `old_rating` has a block of zeros. A program cannot use zero memory
#   and 0 is not an earned rating, so both are missing values written as zeros.
# - `passed_test_count`, `time_ms` and `memory_bytes` are strongly right-skewed: rejected programs fail early.
# - Rounds have four different durations, so `relative_time_s` has to be compared to the duration of its round.
#
# ### 2.2 Rounds over time

# %%
round_stats = (
    df.groupby("round_no")
    .agg(submissions=("submission_id", "size"), participants=("user_id", "nunique"))
    .join(contests.set_index("round_no")[["start_date", "duration_min", "name"]])
)
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.bar(
    round_stats.index, round_stats.submissions, color="steelblue", label="submissions"
)
ax.set_xlabel("round number (time order, Oct 2025 to Oct 2026)")
ax.set_ylabel("submissions")
ax2 = ax.twinx()
ax2.plot(
    round_stats.index,
    round_stats.participants,
    color="darkorange",
    marker="o",
    ms=3,
    label="participants",
)
ax2.set_ylabel("participants")
ax2.grid(False)
ax.set_title("Size of each round")
fig.legend(loc="upper right", bbox_to_anchor=(0.9, 0.88))
plt.show()
display(round_stats.describe().T)

# %% [markdown]
# Rounds differ a lot in size, from about 18,000 to 110,000 submissions, and the last round is the smallest.
#
# ### 2.3 Verdicts and test sets: what did the contestant see?
#
# A Codeforces round judges a submission on a small set of *pretests* during the round. Submissions that pass
# the pretests are re-judged on the full *tests* after the round. The API returns only the **final** verdict,
# so the table counts each verdict by test set to work out what the contestant saw during the round.

# %%
verdict_table = pd.crosstab(df.verdict, df.testset, margins=True)
display(verdict_table.sort_values("All", ascending=False))

fig, ax = plt.subplots(figsize=(9, 3.6))
order = df.verdict.value_counts().index
sns.countplot(data=df, y="verdict", order=order, hue="participant_type", ax=ax)
ax.set_xscale("log")
ax.set_xlabel("submissions (log scale)")
ax.set_ylabel("")
ax.set_title("Final verdicts by participant type")
plt.show()

# %% [markdown]
# **Table interpretation.**
# - Every `OK` was judged on the full tests, and nearly every rejection (`WRONG_ANSWER`, `TIME_LIMIT_EXCEEDED`, ...)
#   happened on the pretests. Those are the rejections a contestant saw during the round.
# - About a thousand rejections happened on the full `TESTS`. These submissions passed the pretests, so during
#   the round they looked accepted. Treating them as live rejections would be an error.
# - `SKIPPED` means the judge discarded the submission.
# - `COMPILATION_ERROR` means the program never ran, so it says nothing about the correctness of the idea.

# %%
skipped_by_user_round = (
    df.assign(is_skipped=df.verdict == "SKIPPED")
    .groupby(["contest_id", "user_id"])
    .agg(
        n=("is_skipped", "size"),
        n_skipped=("is_skipped", "sum"),
        participant_type=("participant_type", "first"),
    )
)
skipped_by_user_round["pattern"] = np.select(
    [
        skipped_by_user_round.n_skipped == 0,
        skipped_by_user_round.n_skipped == skipped_by_user_round.n,
    ],
    ["no skipped submission", "every submission skipped"],
    default="some submissions skipped",
)
display(
    pd.crosstab(
        skipped_by_user_round.pattern,
        skipped_by_user_round.participant_type,
        margins=True,
    )
)

# %% [markdown]
# **Two kinds of skipping.** In 14,317 participant-rounds every submission was skipped, which looks like a
# disqualification. In another 10,107 only some were skipped. The data does not give the reason in either
# case, so to keep things simple these participants are left out of the modelling rows of that round.
#
# ### 2.4 Contestant ratings
#
# The rating before the round (`old_rating`) is the main measure of skill. The histogram shows its shape, and
# the Q-Q plot shows how close it is to a normal distribution, which matters when choosing how to scale it.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
sns.histplot(ratings.old_rating, bins=80, ax=axes[0], color="steelblue")
axes[0].set_title("Rating before the round, as downloaded")
nonzero_rating = ratings.old_rating[ratings.old_rating != 0]
sns.histplot(nonzero_rating, bins=80, ax=axes[1], color="seagreen")
axes[1].set_title("Same, without the zeros")
stats.probplot(
    nonzero_rating.sample(20_000, random_state=SEED), dist="norm", plot=axes[2]
)
axes[2].set_title("Normal Q-Q plot (zeros removed)")
plt.show()

# Every rating row with its round number, in time order for each participant.
rating_path = ratings.merge(
    contests[["contest_id", "round_no"]], on="contest_id"
).sort_values(["user_id", "round_no"])
rating_path["earlier_rounds"] = rating_path.groupby("user_id").cumcount()
print(f"old_rating == 0: {(ratings.old_rating == 0).mean():.1%} of rating rows")
print(
    "is a zero rating always the participant's first round in the data?",
    bool((rating_path.earlier_rounds[rating_path.old_rating == 0] == 0).all()),
)

# %% [markdown]
# **Interpreting the plots.** A rating of 0 only appears in a participant's first round, so it means unknown
# skill, not the lowest skill. Without the zeros most ratings form a bell shape around 1,100, so standardising
# (subtract the mean, divide by the standard deviation) works well. It is still not a normal distribution:
# there is a second group at about 350 to 450 and a smaller one near 650, which show up as a flat step in the
# Q-Q plot.

# %%
# How a rating changes over a participant's first rounds.
rating_path["rating_change"] = rating_path.new_rating - rating_path.old_rating
entered_unrated = rating_path.groupby("user_id").old_rating.transform("first") == 0
rating_path["account"] = np.where(
    entered_unrated, "entered unrated", "entered with a rating"
)
rating_ramp = (
    rating_path[rating_path.earlier_rounds <= 8]
    .groupby(["account", "earlier_rounds"])
    .agg(
        participants=("rating_change", "size"),
        median_rating_before=("old_rating", "median"),
        mean_rating_change=("rating_change", "mean"),
        share_gaining=("rating_change", lambda s: (s > 0).mean()),
    )
)
display(rating_ramp.unstack("account"))

# %%
# If the data had every rated contest, the rating before a round would equal the rating after the previous one.
rating_after_previous = rating_path.groupby("user_id").new_rating.shift()
returning = rating_after_previous.notna()  # not a first round in the data
changed_between = rating_path.old_rating[returning] != rating_after_previous[returning]
print(
    f"rating changed since the previous round in the data: {changed_between.mean():.1%}"
    f" of {returning.sum():,} returning participant-rounds"
)

# %% [markdown]
# **The data does not contain every contest a participant took.** The rating changes between rounds, most
# likely in rated contests of other kinds, so the history features in 3.3 see only part of a contestant's past.
#
# **A new account's rating does not show skill yet.** Accounts that enter the data unrated gain about 420
# points in their first round, 220 in the second and 100 in the third, and nearly all of them gain in the
# first two. These are start-up gains, not real improvement, and they explain the groups near 400 and 650 in
# the histogram. By the fifth round the average change is under 10 points and only about half of the accounts
# gain. Accounts that entered with a rating show the same pattern, only weaker. This is why the model is built
# for contestants with a few rounds behind them (3.4).
#
# ### 2.5 Columns with suspicious values

# %%
merged_time = df.creation_time - df.start_time - df.relative_time_s
print(f"memory_bytes == 0: {(df.memory_bytes == 0).mean():.1%} of submissions")
after_end = (df.relative_time_s > df.duration_s).sum()
print(f"submissions made after the end of their round: {after_end}")

differs = merged_time != 0
print(
    f"creation_time differs from start_time + relative_time_s in {differs.mean():.2%}"
    f" of rows, by at most {merged_time.abs().max()} s"
)
print(f"distinct language labels: {df.language.nunique()}")
display(df.language.value_counts().head(12).to_frame("submissions").T)

# %% [markdown]
# - `memory_bytes` is zero for most submissions, so it cannot be used.
# - Two submissions have a time after their round ended, so they were not made during the round.
# - `creation_time` repeats `relative_time_s`, give or take up to 34 seconds, so it is not needed.
# - `language` has 34 labels, mostly compiler versions of the same few languages.
#
# ### 2.6 When are submissions made, and how often do people take part?

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
timing = df.assign(
    fraction_elapsed=df.relative_time_s / df.duration_s,
    accepted=np.where(df.verdict == "OK", "accepted", "not accepted"),
)
sns.histplot(
    data=timing[timing.fraction_elapsed <= 1],
    x="fraction_elapsed",
    hue="accepted",
    bins=50,
    multiple="stack",
    ax=axes[0],
)
axes[0].set_title("When submissions are made")
axes[0].set_xlabel("fraction of the round elapsed")

rounds_per_user = ratings.groupby("user_id").size()
sns.histplot(
    rounds_per_user, bins=np.arange(0.5, 46.5, 1), ax=axes[1], color="slateblue"
)
axes[1].set_yscale("log")
axes[1].set_title("Rated rounds per participant (log scale)")
axes[1].set_xlabel("rounds attended out of 45")

sns.regplot(
    data=problems,
    x="points",
    y="rating",
    ax=axes[2],
    ci=None,
    scatter_kws={"alpha": 0.5, "s": 18},
    line_kws={"color": "crimson"},
)
rho = stats.spearmanr(problems.points, problems.rating).statistic
axes[2].set_title(f"Problem score vs difficulty rating (Spearman {rho:.2f})")
axes[2].set_xlabel("points (published before the round)")
axes[2].set_ylabel("difficulty rating (assigned after the round)")
plt.show()

print(rounds_per_user.describe().round(2).to_dict())
print(
    {f">= {k} rounds": f"{(rounds_per_user >= k).mean():.1%}" for k in (2, 3, 4, 5, 10)}
)

# %% [markdown]
# - Most submissions come early, and the share that is accepted falls steadily as a round goes on. The last few
#   minutes bring a burst of submissions, most of them not accepted. So time should be a strong predictor.
# - Attendance is very uneven: more than half of the participants appear in at most two of the 45 rounds, so
#   they have little or no history in the data. That is the reason for the choice in 3.4.
# - A problem's difficulty `rating` is set after the round, from how people did, so it is not known when a
#   prediction is made and is left out. `points` is published before the round and follows the rating closely
#   (rank correlation 0.89), so `points` is used as the measure of difficulty.

# %% [markdown]
# ## 3. Data preparation
#
# ### 3.1 Cleaning
#
# Each step below removes or fixes rows for a stated reason and is written to a log, so it is clear where
# every row removed between the raw data and the modelling table went. None of the steps calculates anything
# from the data (no means, no fitted values), so doing them before the train/test split cannot leak
# information from the test rounds.

# %%
cleaning_log = []


def log_step(step, rows_before, rows_after, reason):
    cleaning_log.append(
        {
            "step": step,
            "rows before": rows_before,
            "rows after": rows_after,
            "removed": rows_before - rows_after,
            "reason": reason,
        }
    )


# Step 1. Official contestants only.
n = len(df)
live = df[df.participant_type == "CONTESTANT"].copy()
log_step(
    "keep official contestants",
    n,
    len(live),
    "out-of-competition participants have no rating and 58% of their rows are skipped",
)

# Step 2. Remove impossible rows: submitted after the round ended.
n = len(live)
live = live[live.relative_time_s <= live.duration_s]
log_step(
    "drop submissions after the end of the round",
    n,
    len(live),
    "an in-contest submission cannot be later than the round's duration",
)

# Mark contestants who have a skipped submission in a round
any_skipped = (
    live.assign(is_skipped=live.verdict == "SKIPPED")
    .groupby(["contest_id", "user_id"])
    .is_skipped.transform("max")
)
live["user_round_has_skipped"] = any_skipped.astype(bool)

# Step 3. Derive what the contestant saw during the round (the API stores only the final verdict).
REJECTION_VERDICTS = [
    "WRONG_ANSWER",
    "TIME_LIMIT_EXCEEDED",
    "RUNTIME_ERROR",
    "MEMORY_LIMIT_EXCEEDED",
    "IDLENESS_LIMIT_EXCEEDED",
    "REJECTED",
]
# It passed the pretests during the round
reached_full_tests = live.testset.isin(["TESTS", "CHALLENGES"])
rejected_on_pretests = (live.testset == "PRETESTS") & live.verdict.isin(
    REJECTION_VERDICTS
)
live["live_status"] = np.select(
    [reached_full_tests, rejected_on_pretests],
    ["passed", "rejected"],
    default="unknown",
)
display(pd.crosstab(live.verdict, live.live_status))

n = len(live)
live = live[live.live_status != "unknown"]
log_step(
    "drop submissions with no live result",
    n,
    len(live),
    "compilation errors never ran; "
    "for a submission skipped on the pretests the live result cannot be recovered",
)
corrected = int(
    (
        (live.live_status == "passed")
        & live.verdict.isin(REJECTION_VERDICTS + ["CHALLENGED"])
    ).sum()
)
print(f"rejected in the end but looked accepted during the round: {corrected:,}")

# Step 4. Zeros that really mean "missing", and columns that cannot be used.
live["rating"] = live.old_rating.where(live.old_rating != 0)
print(f"ratings set to missing: {live.rating.isna().sum():,} submission rows")
# Mostly zero, repeated, or the same in every row
live = live.drop(columns=["memory_bytes", "creation_time", "participant_type"])

# Step 5. Reduce 34 compiler labels to 4 language families.
language = live.language
live["language_family"] = np.select(
    [
        language.str.startswith("C++") | language.str.startswith("GNU C"),
        language.str.startswith("Py"),
        language.str.startswith("Java ") | language.str.startswith("Kotlin"),
    ],
    ["C/C++", "Python", "Java/Kotlin"],
    default="Other",
)
display(live.language_family.value_counts(normalize=True).to_frame("share").T)

# %% [markdown]
# ### 3.2 The target and what one row is
#
# The cleaned submissions are now turned into the table the models learn from. One row is a submission that
# was rejected during the round on a problem the contestant had not yet passed. The target `solved_later`
# is 1 if the same contestant gets that problem accepted (`OK`) later in the round, and 0 if not. For example,
# a contestant who submits wrong, wrong, accepted on one problem gives two rows, both with target 1.
#
# Every feature in 3.3 is calculated only from the row itself and from rows that come *earlier in time*. For
# that the table is sorted by round and by time inside the round, and every running count leaves out the
# current row.

# %%
live = live.sort_values(["round_no", "relative_time_s", "submission_id"]).reset_index(
    drop=True
)
live["passed"] = (live.live_status == "passed").astype(int)
live["rejected"] = 1 - live.passed
live["final_ok"] = (live.verdict == "OK").astype(int)

# One group is one contestant working on one problem in one round
by_problem_attempt = live.groupby(
    ["contest_id", "user_id", "problem_index"], sort=False
)
live["attempt_no"] = by_problem_attempt.cumcount() + 1
live["passes_before"] = by_problem_attempt.passed.cumsum() - live.passed
# Modelling rows come before the first pass, so an accept can only come after them
live["solved_later"] = by_problem_attempt.final_ok.transform("max")
live["has_later_submission"] = (
    by_problem_attempt.cumcount(ascending=False) > 0
).astype(int)

# %% [markdown]
# ### 3.3 Feature engineering
#
# A single rejected submission says little on its own: a verdict, a test number and a time. Whether the
# contestant recovers depends on the *situation* around it: how much time is left, how their earlier tries
# went, how hard the problem is for everyone else, and how strong the contestant is. The features below
# describe that situation. Each one uses only what was known at the moment of the rejection.

# %%
t = live.relative_time_s

# Time
live["minutes_left"] = (live.duration_s - t) / 60
live["frac_left"] = 1 - t / live.duration_s

# This attempt, compared with the contestant's own previous attempt (same problem)
live["tests_passed"] = live.passed_test_count
live["run_time_ms"] = live.time_ms
live["minutes_since_prev_attempt"] = (
    t - by_problem_attempt.relative_time_s.shift()
) / 60
live["minutes_since_first_attempt"] = (
    t - by_problem_attempt.relative_time_s.transform("first")
) / 60
live["tests_passed_change"] = (
    live.passed_test_count - by_problem_attempt.passed_test_count.shift()
)
live["same_verdict_as_prev"] = (
    live.verdict == by_problem_attempt.verdict.shift()
).astype(int)

# The contestant's round so far
# Marks the submission that solves a problem: it passed and no earlier one on this problem did
live["first_pass"] = ((live.passed == 1) & (live.passes_before == 0)).astype(int)
by_user_round = live.groupby(["contest_id", "user_id"], sort=False)
live["solved_so_far"] = by_user_round.first_pass.cumsum() - live.first_pass
live["rejections_so_far"] = by_user_round.rejected.cumsum() - live.rejected

# The crowd: what official contestants have done on this problem before this moment
by_problem = live.groupby(["contest_id", "problem_index"], sort=False)

# Share of the submissions on this problem so far that passed (own earlier tries included).
crowd_submissions = by_problem.cumcount()
crowd_passes = by_problem.passed.cumsum() - live.passed
live["crowd_pass_rate"] = crowd_passes / crowd_submissions.where(crowd_submissions > 0)

# How many contestants have solved this problem so far
live["crowd_solvers"] = by_problem.first_pass.cumsum() - live.first_pass
live["first_submission_in_round"] = (by_user_round.cumcount() == 0).astype(int)
by_contest = live.groupby("contest_id", sort=False)
active_so_far = by_contest.first_submission_in_round.cumsum()
live["crowd_solve_share"] = live.crowd_solvers / active_so_far

# Contestants whose first try on this problem failed, and how many of them have solved it since
first_attempt_rejected = by_problem_attempt.rejected.transform("first")
live["joins_failed_pool"] = ((live.attempt_no == 1) & (live.rejected == 1)).astype(int)
live["recovers"] = ((live.first_pass == 1) & (first_attempt_rejected == 1)).astype(int)
in_pool_already = ((live.attempt_no > 1) & (first_attempt_rejected == 1)).astype(int)
crowd_failed = (
    by_problem.joins_failed_pool.cumsum() - live.joins_failed_pool - in_pool_already
)
crowd_recovered = by_problem.recovers.cumsum() - live.recovers
live["crowd_failed_users"] = crowd_failed
live["crowd_recovery_rate"] = crowd_recovered / crowd_failed.where(crowd_failed > 0)

# %% [markdown]
# **History features.** These sum up the contestant's earlier rounds in the dataset.
# The starting table is `rating_changes`, because it lists everyone who was rated in each round.

# %%
# (1) one row per contestant x round x problem
per_problem = (
    live.groupby(["contest_id", "user_id", "problem_index"], sort=False)
    .agg(
        first_attempt_rejected=("rejected", "first"),
        solved=("final_ok", "max"),
    )
    .reset_index()
)
per_problem["recovered"] = per_problem.first_attempt_rejected * per_problem.solved

# (2) one row per contestant x round
per_round = (
    per_problem.groupby(["contest_id", "user_id"], sort=False)
    .agg(
        round_problems_tried=("solved", "size"),
        round_solved=("solved", "sum"),
        round_failed_problems=("first_attempt_rejected", "sum"),
        round_recovered=("recovered", "sum"),
    )
    .reset_index()
)

# (3) running totals over earlier rounds
# Start from everyone who was rated in a round and attach what they did in it
round_info = contests[["contest_id", "round_no", "start_time"]]
history = ratings.merge(round_info, on="contest_id", validate="many_to_one")
history = history.merge(
    per_round, on=["contest_id", "user_id"], how="left", validate="one_to_one"
)

round_columns = per_round.columns.drop(["contest_id", "user_id"])
history[round_columns] = history[round_columns].fillna(0)

# Totals over the contestant's earlier rounds
history = history.sort_values(["user_id", "round_no"]).reset_index(drop=True)
by_user = history.groupby("user_id", sort=False)
history["hist_rounds"] = by_user.cumcount()
for column in round_columns:
    total = "hist_" + column.removeprefix("round_")
    history[total] = by_user[column].cumsum() - history[column]

# Some informative rates
n_rounds = history.hist_rounds
n_tried = history.hist_problems_tried
n_failed = history.hist_failed_problems
history["hist_solved_per_round"] = history.hist_solved / n_rounds.where(n_rounds > 0)
history["hist_accept_rate"] = history.hist_solved / n_tried.where(n_tried > 0)
history["hist_recovery_rate"] = history.hist_recovered / n_failed.where(n_failed > 0)

previous_start = by_user.start_time.shift()
history["days_since_last_round"] = (history.start_time - previous_start) / 86_400
history["last_rating_change"] = by_user.new_rating.shift() - by_user.old_rating.shift()

HISTORY_FEATURES = [
    "hist_rounds",
    "hist_solved_per_round",
    "hist_accept_rate",
    "hist_failed_problems",
    "hist_recovery_rate",
    "days_since_last_round",
    "last_rating_change",
]
example_columns = ["user_id", "round_no", "old_rating", *HISTORY_FEATURES]
display(history.query("user_id == 5")[example_columns].head(6))

# %% [markdown]
# ### 3.4 Build the modelling table
#
# **Rows.** Rejected submissions on a problem the contestant has not passed yet.
#
# **Who the model is for.** Contestants with at least 3 earlier rounds in the data.
# With fewer, the history features are empty or based on one or two rounds.

# %%
MIN_PRIOR_ROUNDS = 3
TARGET = "solved_later"

attempts = live[(live.live_status == "rejected") & (live.passes_before == 0)]
log_step(
    "select the modelling rows: rejected submissions on a not-yet-passed problem",
    len(live),
    len(attempts),
    "one row is a rejection before the first pass; all other submissions are left out",
)
n = len(attempts)
attempts = attempts[~attempts.user_round_has_skipped]
log_step(
    "modelling rows: drop contestants with a skipped submission in the round",
    n,
    len(attempts),
    "the data does not say why a submission was skipped",
)
attempts = attempts.merge(
    history[["contest_id", "user_id", *HISTORY_FEATURES]],
    on=["contest_id", "user_id"],
    how="left",
    validate="many_to_one",
)
assert attempts.hist_rounds.notna().all()

n = len(attempts)
model_df = attempts[attempts.hist_rounds >= MIN_PRIOR_ROUNDS].reset_index(drop=True)
log_step(
    f"population: at least {MIN_PRIOR_ROUNDS} earlier rounds",
    n,
    len(model_df),
    "history features need earlier rounds to exist",
)

NUMERIC = [
    "minutes_left",
    "frac_left",
    "attempt_no",
    "tests_passed",
    "run_time_ms",
    "minutes_since_prev_attempt",
    "minutes_since_first_attempt",
    "tests_passed_change",
    "same_verdict_as_prev",
    "solved_so_far",
    "rejections_so_far",
    "problem_points",
    "problem_position",
    "crowd_solvers",
    "crowd_solve_share",
    "crowd_pass_rate",
    "crowd_failed_users",
    "crowd_recovery_rate",
    "rating",
    *HISTORY_FEATURES,
]
CATEGORICAL = ["verdict", "language_family"]
FEATURES = NUMERIC + CATEGORICAL
# These must not be used as features, they are known only after the round
LEAKY = [
    "new_rating",
    "rank",
    "rating_update_time",
    "has_later_submission",
    "final_ok",
]
assert not set(LEAKY) & set(FEATURES)
ID_COLUMNS = ["submission_id", "contest_id", "round_no", "user_id", "problem_index"]

model_df = model_df[ID_COLUMNS + FEATURES + [TARGET, "has_later_submission"]]
display(pd.DataFrame(cleaning_log))
n_contestants = model_df.user_id.nunique()
print(f"modelling table: {len(model_df):,} rows, {n_contestants:,} contestants")

# %% [markdown]
# ### 3.5 Train, validation and test split
#
# Rows from the same round are related: they share the problems, the crowd and the contestants. A random split
# would put rows from the same round on both sides, and the model could learn how hard a round was from that
# round's own training rows. So the split is by whole round, in time order, which is also how the model would
# be used: trained on past rounds, applied to a new one.
#
# Training rounds are used for fitting and tuning, validation rounds for comparing the models and choosing the
# final one and its threshold, and test rounds for one final evaluation. Rounds 1 to 3 give no rows, because
# nobody has three earlier rounds yet.

# %%
TRAIN_END, VALID_END = 35, 40
model_df["split"] = np.select(
    [model_df.round_no <= TRAIN_END, model_df.round_no <= VALID_END],
    ["train", "validation"],
    default="test",
)
train = model_df[model_df.split == "train"]
valid = model_df[model_df.split == "validation"]
test = model_df[model_df.split == "test"]
X_train, y_train = train[FEATURES], train[TARGET]
X_valid, y_valid = valid[FEATURES], valid[TARGET]
X_test, y_test = test[FEATURES], test[TARGET]

split_summary = model_df.groupby("split", sort=False).agg(
    rounds=("round_no", lambda s: f"{s.min()}-{s.max()}"),
    rows=(TARGET, "size"),
    share=(TARGET, lambda s: len(s) / len(model_df)),
    contestants=("user_id", "nunique"),
    solved_later=(TARGET, "mean"),
)
display(split_summary)

# %% [markdown]
# ## 4. Exploratory analysis of the modelling table
#
# From here on, only the **training rounds** are explored. Looking at the test rows while deciding on features
# and transformations would leak information from them.
#
# ### 4.1 The target

# %%
never_retried = (train.loc[y_train == 0, "has_later_submission"] == 0).mean()
print(f"unsolved rows where the contestant did not try again: {never_retried:.1%}")

by_round = train.groupby("round_no").agg(solved_later=(TARGET, "mean"))
fig, axes = plt.subplots(1, 2, figsize=(14, 3.6))
outcome = y_train.map({0: "not solved", 1: "solved later"})
names = ["not solved", "solved later"]
sns.countplot(
    x=outcome, order=names, hue=outcome, hue_order=names, ax=axes[0], legend=False
)
axes[0].set_title("Class balance (training rounds)")
axes[0].set_xlabel("")
unfiltered = attempts[attempts.round_no <= TRAIN_END].groupby("round_no")[TARGET].mean()
axes[1].plot(
    unfiltered.index,
    unfiltered,
    marker=".",
    color="silver",
    label="all contestants (no attendance filter)",
)
axes[1].plot(
    by_round.index,
    by_round.solved_later,
    marker="o",
    color="teal",
    label="modelling population",
)
axes[1].axhline(y_train.mean(), ls="--", color="grey", label="training average")
axes[1].set_title("Share solved later, by round")
axes[1].set_xlabel("round number")
axes[1].set_ylim(0, 1)
axes[1].legend()
plt.show()

lowest, highest = by_round.solved_later.min(), by_round.solved_later.max()
trend = stats.spearmanr(by_round.index, by_round.solved_later).statistic
print(f"share solved later per round: from {lowest:.2f} to {highest:.2f}")
print(f"rank correlation of that share with the round number: {trend:.2f}")

# %%
# Did the share go up because later rounds had easier problems?
set_rating = problems.merge(contests[["contest_id", "round_no"]], on="contest_id")
set_rating = set_rating.groupby("round_no").rating.mean().loc[by_round.index]
with_number = stats.spearmanr(set_rating.index, set_rating).statistic
with_share = stats.spearmanr(set_rating, by_round.solved_later).statistic
print("rank correlation of a round's mean problem rating")
print(f"  with the round number: {with_number:.2f}")
print(f"  with the round's share solved later: {with_share:.2f}")

# %%
# Every rejection is a row, so one failed problem can give several rows
failed_problems = train.groupby(["contest_id", "user_id", "problem_index"])[TARGET].agg(
    rows="size", solved="max"
)
rows_per_problem = failed_problems.groupby("solved").rows.mean()
print(f"rows per problem that stays unsolved: {rows_per_problem[0]:.2f}")
print(f"rows per problem that is solved later: {rows_per_problem[1]:.2f}")
print(f"solved later: {failed_problems.solved.mean():.1%} of the failed problems")
print(f"solved later: {y_train.mean():.1%} of the rows")

# %% [markdown]
# **Findings.**
# - The classes are a little uneven (about 57/43), so balanced accuracy is reported next to accuracy.
# - The share solved later goes up over the year, probably because later rounds had easier problems. A
#   model trained on earlier rounds will meet a higher share later, so the split is by time and calibration
#   is checked.
# - A problem that stays unsolved gives more rows than one that is solved later, so repeated failures count
#   more in training and in the scores.
# - More than a third of the unsolved rows are the contestant's last try, so the target mixes being able to
#   fix the solution with choosing to keep trying.
#
# ### 4.2 Summary statistics of the features

# %%
feature_stats = describe_numeric(train[NUMERIC])
display(feature_stats)
display(train[CATEGORICAL].describe().T)

# Mean of each feature for the two outcomes
class_means = (
    train.groupby(TARGET)[NUMERIC]
    .mean()
    .T.rename(columns={0: "mean if not solved", 1: "mean if solved later"})
)
class_means["standardised difference"] = (
    class_means["mean if solved later"] - class_means["mean if not solved"]
) / train[NUMERIC].std()
display(class_means.sort_values("standardised difference", key=abs, ascending=False))

# %% [markdown]
# **Findings.**
# - Two features are missing on every first attempt, because there is no previous attempt, and a rate is
#   missing when there is nothing to divide by. So the median is filled in and a 0/1 column marks the gap.
# - The scales differ a lot (`crowd_solvers` in thousands, rates between 0 and 1), so logistic regression
#   and the neural network need scaled inputs.
# - Many count features have a long right tail, so they get a log transform before scaling.
#
# ### 4.3 How the outcome depends on the main features
#
# Each panel shows the share solved later for groups of one feature.


# %%
def rate_by(frame, column, bins=None, labels=None):
    """Share solved later and number of rows for each group of `column`."""
    groups = (
        frame[column]
        if bins is None
        else pd.cut(frame[column], bins=bins, labels=labels, include_lowest=True)
    )
    return frame.groupby(groups, observed=True)[TARGET].agg(["mean", "size"])


fig, axes = plt.subplots(2, 3, figsize=(17, 8))
panels = [
    (
        "minutes_left",
        [0, 5, 10, 20, 30, 45, 60, 90, 120, 180],
        None,
        "minutes left in the round",
    ),
    (
        "rating",
        [-100, 800, 1000, 1200, 1400, 1600, 1900, 2400],
        None,
        "rating before the round",
    ),
    (
        "attempt_no",
        [0, 1, 2, 3, 4, 5, 7, 10, 50],
        ["1", "2", "3", "4", "5", "6-7", "8-10", "11+"],
        "attempt number on this problem",
    ),
    (
        "problem_position",
        [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1],
        None,
        "problem position in the round (0 = first)",
    ),
    (
        "crowd_recovery_rate",
        [0, 0.2, 0.4, 0.6, 0.8, 1],
        None,
        "share of other failed contestants who have recovered so far",
    ),
    (
        "hist_recovery_rate",
        [0, 0.2, 0.4, 0.6, 0.8, 1],
        None,
        "contestant's recovery rate in earlier rounds",
    ),
]
for ax, (column, bins, labels, title) in zip(axes.flat, panels):
    rates = rate_by(train, column, bins, labels)
    ax.bar(rates.index.astype(str), rates["mean"], color="teal")
    ax.axhline(y_train.mean(), ls="--", color="grey")
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("share solved later")
    ax.tick_params(axis="x", rotation=30)
plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
verdict_rates = rate_by(train, "verdict").sort_values("mean")
axes[0].barh(verdict_rates.index, verdict_rates["mean"], color="slateblue")
axes[0].set_title("Share solved later, by rejection verdict")
axes[0].set_xlim(0, 1)

time_band = pd.cut(train.minutes_left, [0, 10, 30, 60, 90, 180], include_lowest=True)
rating_band = pd.cut(train.rating, [-100, 1000, 1200, 1400, 1600, 2400])
interaction = train.pivot_table(
    index=rating_band, columns=time_band, values=TARGET, aggfunc="mean", observed=True
)
sns.heatmap(
    interaction.iloc[::-1],
    annot=True,
    fmt=".2f",
    cmap="viridis",
    vmin=0,
    vmax=1,
    ax=axes[1],
)
axes[1].set_title("Share solved later: rating x minutes left")
axes[1].set_xlabel("minutes left")
axes[1].set_ylabel("rating")

sns.boxplot(
    data=train.sample(50_000, random_state=SEED),
    x=TARGET,
    y="minutes_left",
    hue=TARGET,
    ax=axes[2],
    legend=False,
)
axes[2].set_xticks([0, 1], ["not solved", "solved later"])
axes[2].set_xlabel("")
axes[2].set_title("Minutes left, by outcome")
plt.show()
display(verdict_rates.rename(columns={"mean": "share solved later", "size": "rows"}))

# %% [markdown]
# **Findings.**
# - Time left has the strongest effect, and it is not a straight line: under 5% are solved later in the last
#   five minutes, about 50% with 45 to 60 minutes left and above 80% with two hours or more left.
# - Higher-rated contestants recover more often (38% below a rating of 800, 64% above 1,900). Every extra
#   attempt lowers the chance (67% after the first rejection, 20% from the eleventh), and so does a later
#   problem (83% on the first, 12% on the last).
# - The crowd recovery rate does not go steadily up or down. It is low early in a round, when the most time is
#   left, so on its own it says little.
# - Rating and time left work together: in the last ten minutes rating makes no difference, with 90 or more
#   minutes left it makes a large one. A linear model cannot pick this up by itself, but trees and neural
#   networks can.
# - Time, memory and idleness limit rejections are recovered less often than wrong answers and runtime errors.
#
# ### 4.4 Correlations
#
# Most features are skewed counts, so the matrix uses Spearman rank correlation, which skew and outliers
# affect much less. The two categorical features are compared with the target using Cramér's V.

# %%
correlation = train[NUMERIC + [TARGET]].corr(method="spearman")
fig, ax = plt.subplots(figsize=(13, 10.5))

# Only show the lower triangle
mask = np.triu(np.ones_like(correlation, dtype=bool), k=1)
sns.heatmap(
    correlation,
    mask=mask,
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    annot=True,
    fmt=".2f",
    annot_kws={"size": 6.5},
    linewidths=0.3,
    cbar_kws={"shrink": 0.7},
    ax=ax,
)
ax.set_title("Spearman correlation matrix (training rounds)")
plt.show()


# %%
def cramers_v(a, b):
    """How strongly two categorical columns are linked (0 = nope, 1 = fully)."""
    table = pd.crosstab(a, b)
    chi2 = stats.chi2_contingency(table).statistic
    return np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))


for column in CATEGORICAL:
    v = cramers_v(train[column], y_train)
    print(f"Cramér's V of {column} with the target: {v:.2f}")

# %% [markdown]
# **Findings.**
# - The two time features are linked to the target most strongly, then the crowd pass rate, rejections so far
#   and problem position. Rating on its own is weak.
# - The two time features are almost the same thing. Both are kept: `minutes_left` is the actual time left and
#   `frac_left` lets rounds of different length be compared.
# - Other features repeat each other too: rating and past problems solved per round (0.92), problem position
#   and problems solved so far (0.88). This does not hurt tree-based models, but one logistic regression
#   coefficient from such a group says little on its own.
# - No feature has a correlation with the target near 1, so nothing looks like a leak.
#
# ### 4.5 Skewness and outliers

# %%
q1, q3 = train[NUMERIC].quantile(0.25), train[NUMERIC].quantile(0.75)
iqr = q3 - q1
outside = (
    (train[NUMERIC] < q1 - 1.5 * iqr) | (train[NUMERIC] > q3 + 1.5 * iqr)
).mean() * 100
outlier_table = pd.DataFrame(
    {
        "skew": train[NUMERIC].skew(),
        "outside 1.5 IQR %": outside,
        "min": train[NUMERIC].min(),
        "99th percentile": train[NUMERIC].quantile(0.99),
        "max": train[NUMERIC].max(),
    }
)
display(outlier_table.sort_values("skew", ascending=False))

# Log transform for right-skewed features with no negative values
LOG_FEATURES = [
    c
    for c in NUMERIC
    if outlier_table.loc[c, "skew"] > 1 and outlier_table.loc[c, "min"] >= 0
]
PLAIN_FEATURES = [c for c in NUMERIC if c not in LOG_FEATURES]
print("log-transformed features:", LOG_FEATURES)

fig, axes = plt.subplots(1, 4, figsize=(17, 3.4))
for ax, (column, transform, label) in zip(
    axes,
    [
        ("attempt_no", None, "raw"),
        ("attempt_no", np.log1p, "log1p"),
        ("crowd_solvers", None, "raw"),
        ("crowd_solvers", np.log1p, "log1p"),
    ],
):
    values = train[column] if transform is None else transform(train[column])
    sns.histplot(
        values, bins=40, ax=ax, color="indianred" if transform is None else "seagreen"
    )
    ax.set_title(f"{column} ({label}), skew {values.skew():.1f}")
    ax.set_xlabel("")
plt.show()

# %% [markdown]
# **Decision.** The extreme values are real (a contestant can submit 46 times, a problem can have 17,000
# solvers), so no rows are deleted. The skewed features get `log1p` (log of 1 + x) for the models that need
# scaling. For `crowd_solvers` the log goes too far and the tail ends up on the left (skew -1.6), but its
# largest values are no longer far from the rest. Trees only compare a value with a cut-off, so a log changes
# nothing for them.

# %% [markdown]
# ## 5. Preprocessing pipelines
#
# The remaining steps learn something from the data (medians, means, standard deviations, lists of
# categories), so they go inside a scikit-learn `Pipeline`, which fits them on the training rows only, also
# inside every cross-validation fold. `verdict` and `language_family` are one-hot encoded because they are
# categories with no order.
#
# Two versions are built: a scaled one for logistic regression and the neural network, and
# an unscaled one for gradient boosting, whose trees do not depend on the scale of a feature.


# %%
def make_preprocessor(scaled):
    """`scaled=True` adds the log transform and the scaling."""
    one_hot = OneHotEncoder(
        handle_unknown="infrequent_if_exist", min_frequency=200, sparse_output=False
    )
    if not scaled:
        return ColumnTransformer(
            [
                (
                    "numeric",
                    SimpleImputer(strategy="median", add_indicator=True),
                    NUMERIC,
                ),
                ("categorical", one_hot, CATEGORICAL),
            ]
        )
    log_then_scale = Pipeline(
        [
            # log1p leaves missing values missing, so it can come before the filling
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    impute_then_scale = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("skewed", log_then_scale, LOG_FEATURES),
            ("numeric", impute_then_scale, PLAIN_FEATURES),
            ("categorical", one_hot, CATEGORICAL),
        ]
    )


example = make_preprocessor(scaled=True).fit(X_train)
transformed = example.transform(X_train)
print(f"{len(FEATURES)} features become {transformed.shape[1]} model inputs")
print("missing values left:", int(np.isnan(transformed).sum()))

# %% [markdown]
# **Does scaling matter here?** A quick check with logistic regression, scored on the validation rounds.

# %%
check_rows = train.sample(60_000, random_state=SEED)
scaling_check = {}
for label, preprocessor in [
    ("without scaling", make_preprocessor(scaled=False)),
    ("with log + scaling", make_preprocessor(scaled=True)),
]:
    with warnings.catch_warnings():
        # unscaled logistic regression warns that it did not converge
        warnings.simplefilter("ignore")
        fitted = Pipeline(
            [("prep", preprocessor), ("model", LogisticRegression(max_iter=300))]
        ).fit(check_rows[FEATURES], check_rows[TARGET])
    scaling_check[label] = roc_auc_score(y_valid, fitted.predict_proba(X_valid)[:, 1])
display(pd.Series(scaling_check, name="validation ROC-AUC").to_frame())

# %% [markdown]
# Yes. Without the log transform and scaling, logistic regression loses about 0.04 ROC-AUC: the penalty
# treats features on very different scales unequally, and the fitting does not finish within its 300
# iterations.

# %% [markdown]
# ## 6. Model training and hyperparameter tuning
#
# ### 6.1 Algorithms
#
# Three algorithms of three different kinds are compared:
# logistic regression (a linear model), gradient boosting (trees built one after another) and a neural network.
#
# ### 6.2 Validation scheme and tuning metric
#
# - The cross-validation folds follow time, because a shuffled k-fold would train on later rounds and
#   validate on earlier ones.
# - The tuning metric is ROC-AUC. Log loss is recorded too, because it also checks the probabilities.
# - The search runs on a random sample of 150,000 training rows to keep the notebook fast.


# %%
def expanding_round_folds(round_numbers, n_folds=4, rounds_per_fold=4):
    """Each fold validates on a block of rounds and trains on all earlier rounds."""
    round_numbers = np.asarray(round_numbers)
    rounds = np.sort(np.unique(round_numbers))
    folds = []
    for fold in range(n_folds, 0, -1):
        start = len(rounds) - fold * rounds_per_fold
        block = rounds[start : start + rounds_per_fold]
        folds.append(
            (
                np.flatnonzero(round_numbers < block[0]),
                np.flatnonzero(np.isin(round_numbers, block)),
            )
        )
    return folds


tune_rows = train.sample(150_000, random_state=SEED)
X_tune, y_tune = tune_rows[FEATURES], tune_rows[TARGET]
cv_folds = expanding_round_folds(tune_rows.round_no)
for i, (fit_idx, val_idx) in enumerate(cv_folds, start=1):
    fit_rounds = tune_rows.round_no.iloc[fit_idx]
    val_rounds = tune_rows.round_no.iloc[val_idx]
    print(
        f"fold {i}: train on rounds {fit_rounds.min()}-{fit_rounds.max()},"
        f" validate on rounds {val_rounds.min()}-{val_rounds.max()}"
    )

# %% [markdown]
# ### 6.3 Search spaces
#
# Grid search is used where there are few combinations. Gradient boosting has five hyperparameters, so a
# randomised search tries 20 of its 324 combinations.
#
# Gradient boosting and the neural network both stop early: they leave out a random 10% of their training
# rows and stop when the result on those rows no longer improves, so `max_iter` is an upper limit.

# %%
scaled_prep, tree_prep = make_preprocessor(scaled=True), make_preprocessor(scaled=False)
candidates = {
    "Logistic regression": (
        Pipeline([("prep", scaled_prep), ("model", LogisticRegression(max_iter=1000))]),
        {
            "model__C": [0.001, 0.01, 0.1, 1, 10],
            "model__class_weight": [None, "balanced"],
        },
    ),
    "Gradient boosting": (
        Pipeline(
            [
                ("prep", tree_prep),
                ("model", HistGradientBoostingClassifier(random_state=SEED)),
            ]
        ),
        {
            "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
            "model__max_iter": [100, 200, 400],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [20, 50, 200],
            "model__l2_regularization": [0.0, 1.0, 10.0],
        },
    ),
    "Neural network": (
        Pipeline(
            [
                ("prep", scaled_prep),
                (
                    "model",
                    MLPClassifier(early_stopping=True, max_iter=80, random_state=SEED),
                ),
            ]
        ),
        {
            "model__hidden_layer_sizes": [(32,), (64, 32), (128, 64)],
            "model__alpha": [1e-4, 1e-2],
        },
    ),
}
SCORING = {"roc_auc": "roc_auc", "log_loss": "neg_log_loss"}

searches, cv_tables = {}, []
for name, (pipeline, space) in candidates.items():
    common = dict(
        scoring=SCORING,
        refit=False,
        cv=cv_folds,
        n_jobs=N_JOBS,
        return_train_score=True,
    )

    if name == "Gradient boosting":
        search = RandomizedSearchCV(
            pipeline, space, n_iter=20, random_state=SEED, **common
        )
    else:
        search = GridSearchCV(pipeline, space, **common)
    search.fit(X_tune, y_tune)

    results = pd.DataFrame(search.cv_results_)
    results["model"] = name
    results["params"] = results.params.map(
        lambda p: {k.removeprefix("model__"): v for k, v in p.items()}
    )
    results = results.sort_values("mean_test_roc_auc", ascending=False)

    # Best ROC-AUC wins; if tied, the lower log loss wins
    tied = results[
        results.mean_test_roc_auc >= results.mean_test_roc_auc.max() - 0.0005
    ]
    searches[name] = tied.sort_values("mean_test_log_loss", ascending=False).iloc[0]
    results["chosen"] = results.index == searches[name].name
    cv_tables.append(results)
    print(f"{name}: {len(results)} configurations, chosen: {searches[name].params}")

cv_results = pd.concat(cv_tables, ignore_index=True)
cv_results["cv_roc_auc"] = cv_results.mean_test_roc_auc
cv_results["cv_roc_auc_std"] = cv_results.std_test_roc_auc
cv_results["train_roc_auc"] = cv_results.mean_train_roc_auc
cv_results["overfit_gap"] = cv_results.train_roc_auc - cv_results.cv_roc_auc
cv_results["cv_log_loss"] = -cv_results.mean_test_log_loss
cv_results = cv_results[
    [
        "model",
        "params",
        "chosen",
        "cv_roc_auc",
        "cv_roc_auc_std",
        "train_roc_auc",
        "overfit_gap",
        "cv_log_loss",
        "mean_fit_time",
    ]
]

# %%
with pd.option_context(
    "display.max_colwidth", 120, "display.float_format", lambda v: f"{v:.4f}"
):
    for name in candidates:
        table = cv_results[cv_results.model == name].drop(columns="model")
        rank = np.arange(len(table))
        print(f"\n{name}: top 3, the chosen one and the worst configuration")
        display(table[(rank < 3) | table.chosen | (rank == len(table) - 1)])

# %%
# Training and validation scores for each value of a model's main hyperparameter
main_parameter = {
    "Logistic regression": "C",
    "Gradient boosting": "learning_rate",
    "Neural network": "hidden_layer_sizes",
}

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, name in zip(axes, main_parameter):
    parameter = main_parameter[name]
    table = cv_results[cv_results.model == name].copy()
    table["value"] = [p[parameter] for p in table.params]

    best = table.sort_values("cv_roc_auc", ascending=False).drop_duplicates("value")
    best = best.sort_values("value")
    labels = [str(p[parameter]) for p in best.params]

    ax.plot(
        labels, best.train_roc_auc, marker="o", color="grey", label="training folds"
    )
    ax.plot(
        labels, best.cv_roc_auc, marker="o", color="crimson", label="validation folds"
    )
    ax.set_title(name, fontsize=11)
    ax.set_xlabel(parameter)
    ax.tick_params(axis="x", rotation=30)
axes[0].set_ylabel("ROC-AUC of the best configuration")
axes[0].legend()
plt.show()

# %% [markdown]
# **What the search shows.**
# - Tuning changes little: the best and the worst configuration of a model differ by 0.003 to 0.008 ROC-AUC.
# - Several chosen values are at the edge of the searched range: `C = 10`, the largest `max_iter`,
#   `min_samples_leaf` and `l2_regularization` for gradient boosting, and the smallest network. With so little
#   between the best and the worst configuration, a wider search would probably gain little.
# - Gradient boosting overfits: its training scores are clearly above its validation scores (the
#   `overfit_gap` column). Logistic regression does not.
# - The smallest neural network is the best one. The two larger ones score higher in training and lower in
#   validation.
# - `class_weight="balanced"` gives the same ROC-AUC and a worse log loss, so it is not used.

# %% [markdown]
# ### 6.4 Refit the chosen configurations on all training rounds (4 to 35)


# %%
def fit_model(name, rows):
    """Fit model (name) with its tuned hyperparameters on the given rows."""
    pipeline, _ = candidates[name]
    model = clone(pipeline)
    params = searches[name].params
    model.named_steps["model"].set_params(**params)
    return model.fit(rows[FEATURES], rows[TARGET])


models = {name: fit_model(name, train) for name in candidates}

# %% [markdown]
# ## 7. Evaluation
#
# ### 7.1 Metrics and why they were chosen
#
# - ROC-AUC is the main metric for comparing the models: it needs no threshold and is not affected by the
#   share solved later changing between rounds. PR-AUC is reported next to it because the classes are uneven.
# - Brier score and log loss check the probabilities themselves, because the app shows a probability.
# - Accuracy, balanced accuracy, precision, recall, specificity and F1 describe the decisions at a threshold
#   (0.5 unless stated otherwise). Balanced accuracy counts both classes equally, and the last four show the
#   two kinds of error separately.


# %%
def evaluate(y_true, probability, threshold=0.5):
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()

    return {
        "ROC-AUC": roc_auc_score(y_true, probability),
        "PR-AUC": average_precision_score(y_true, probability),
        "Brier": brier_score_loss(y_true, probability),
        "Log loss": log_loss(y_true, probability),
        "Accuracy": accuracy_score(y_true, predicted),
        "Balanced acc.": balanced_accuracy_score(y_true, predicted),
        "Precision": precision_score(y_true, predicted, zero_division=0),
        "Recall (TPR)": tp / (tp + fn),
        "Specificity (TNR)": tn / (tn + fp),
        "F1": f1_score(y_true, predicted),
    }


def predict_all(fitted_models, X):
    return pd.DataFrame(
        {name: model.predict_proba(X)[:, 1] for name, model in fitted_models.items()},
        index=X.index,
    )


def metric_table(y_true, probabilities):
    return pd.DataFrame(
        {name: evaluate(y_true, probabilities[name]) for name in probabilities}
    ).T


valid_probability = predict_all(models, X_valid)
valid_metrics = metric_table(y_valid, valid_probability)
with pd.option_context("display.float_format", lambda v: f"{v:.4f}"):
    display(valid_metrics)
print(f"share solved later in the validation rounds: {y_valid.mean():.4f}")

# %% [markdown]
# **Interpreting the validation results.** The neural network and gradient boosting score about the same,
# and logistic regression is 0.01 ROC-AUC behind. All three do much better than always predicting "solved
# later", the larger class, which would be right 62% of the time.

# %% [markdown]
# ### 7.2 Model selection on the validation rounds

# %%
# The highest validation ROC-AUC wins; if tied, the lower Brier score wins
close = valid_metrics[
    valid_metrics["ROC-AUC"] >= valid_metrics["ROC-AUC"].max() - 0.002
]
FINAL = close["Brier"].idxmin()
print(f"within 0.002 of the best: {list(close.index)} -> final model: {FINAL}")

# Threshold with the highest balanced accuracy on the validation rounds
grid = np.linspace(0.05, 0.95, 91)
balanced = [
    balanced_accuracy_score(y_valid, valid_probability[FINAL] >= t) for t in grid
]
THRESHOLD = round(float(grid[int(np.argmax(balanced))]), 2)
print(f"chosen threshold: {THRESHOLD:.2f}, balanced accuracy {max(balanced):.4f}")

# %% [markdown]
# **Decision.** Gradient boosting and the neural network are within 0.002 ROC-AUC of each other and the neural
# network has the slightly lower Brier score, so the rule picks the neural network. The difference is too
# small to call either of them better.
#
# **Threshold.** At 0.50 the model says "solved later" too easily: it finds 87% of the solved cases but only
# 60% of the unsolved ones. Balanced accuracy counts both classes equally and "not solved" is the smaller
# class, so the best threshold is near the share of solved cases (0.62) and not at 0.50.

# %% [markdown]
# ### 7.3 Final evaluation on the test rounds
#
# Every model is refitted with its tuned hyperparameters on the training and validation rounds together (4 to
# 40) and scored once on the test rounds (41 to 45).

# %%
train_valid = model_df[model_df.split != "test"]
final_models = {name: fit_model(name, train_valid) for name in candidates}
test_probability = predict_all(final_models, X_test)
test_metrics = metric_table(y_test, test_probability)
with pd.option_context("display.float_format", lambda v: f"{v:.4f}"):
    display(test_metrics)
    print(f"Final model ({FINAL}) at the validation-chosen threshold {THRESHOLD:.2f}")
    display(
        pd.DataFrame(
            {
                "threshold 0.50": evaluate(y_test, test_probability[FINAL]),
                f"threshold {THRESHOLD:.2f}": evaluate(
                    y_test, test_probability[FINAL], THRESHOLD
                ),
            }
        ).T
    )
    display(test_probability.mean().to_frame("mean predicted").T)
    print(f"share solved later in the test rounds: {y_test.mean():.4f}")
    print(f"share solved later in rounds 4 to 40: {train_valid[TARGET].mean():.4f}")

# %% [markdown]
# **Interpreting the test results.**
# - Gradient boosting and the neural network swap places, still 0.001 ROC-AUC apart, and logistic regression
#   is again third.
# - Every model's ROC-AUC is about 0.02 higher than on the validation rounds. Three different models rising
#   by almost the same amount may say as much about the test rounds as about the five extra training rounds.
# - The probabilities are about right on average, although fewer rows were solved later in the rounds the
#   models were trained on.
# - The threshold chosen on validation also works on the test rounds: balanced accuracy goes up, at the
#   cost of some recall.

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
palette = dict(zip(final_models, sns.color_palette("tab10", len(final_models))))
for name in final_models:
    p = test_probability[name]
    style = dict(color=palette[name], lw=2.4 if name == FINAL else 1.3)
    fpr, tpr, _ = roc_curve(y_test, p)
    axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_test, p):.3f})", **style)
    precision, recall, _ = precision_recall_curve(y_test, p)
    axes[1].plot(
        recall,
        precision,
        label=f"{name} ({average_precision_score(y_test, p):.3f})",
        **style,
    )
    observed, predicted = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
    axes[2].plot(
        predicted,
        observed,
        marker="o",
        ms=3,
        label=f"{name} (Brier {brier_score_loss(y_test, p):.3f})",
        **style,
    )
axes[0].plot([0, 1], [0, 1], color="black", lw=0.8)
axes[0].set(
    title="ROC curves (test rounds)",
    xlabel="false positive rate",
    ylabel="true positive rate",
)
axes[1].set(title="Precision-recall curves", xlabel="recall", ylabel="precision")
axes[2].plot([0, 1], [0, 1], color="black", lw=0.8)
axes[2].set(
    title="Calibration: predicted vs observed",
    xlabel="mean predicted probability",
    ylabel="observed share solved later",
)
for ax in axes:
    ax.legend(fontsize=8)
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, threshold in zip(axes, (0.5, THRESHOLD)):
    matrix = confusion_matrix(y_test, test_probability[FINAL] >= threshold)
    share = matrix / matrix.sum(axis=1, keepdims=True)  # share of each true class
    labels = np.array(
        [
            [f"{count:,}\n{part:.1%}" for count, part in zip(row_counts, row_share)]
            for row_counts, row_share in zip(matrix, share)
        ]
    )
    sns.heatmap(
        share,
        annot=labels,
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=1,
        cbar=False,
        ax=ax,
        xticklabels=["predicted: not solved", "predicted: solved later"],
        yticklabels=["actual: not solved", "actual: solved later"],
    )
    ax.set_title(f"{FINAL}, threshold {threshold:.2f}")
plt.show()

# %% [markdown]
# **Curves and errors.** The curves of the three models lie almost on top of each other, and the calibration
# curves follow the diagonal, so a predicted 70% means about 70%. At 0.50 the final model's main error is a
# false "solved later"; at 0.65 the two error rates are closer.

# %% [markdown]
# ## 8. Interpretation: which features drive the final model?
#
# Permutation importance shuffles one feature at a time in 20,000 test rows and measures how much ROC-AUC
# drops. Correlated features share their importance, so a group of them can look less important.

# %%
final_model = final_models[FINAL]
importance_rows = test.sample(20_000, random_state=SEED)
importance = permutation_importance(
    final_model,
    importance_rows[FEATURES],
    importance_rows[TARGET],
    scoring="roc_auc",
    n_repeats=5,
    random_state=SEED,
    n_jobs=N_JOBS,
)
importance_table = pd.DataFrame(
    {"drop in ROC-AUC": importance.importances_mean, "std": importance.importances_std},
    index=FEATURES,
).sort_values("drop in ROC-AUC", ascending=False)
fig, ax = plt.subplots(figsize=(8.5, 7))
ax.barh(
    importance_table.index[::-1],
    importance_table["drop in ROC-AUC"][::-1],
    xerr=importance_table["std"][::-1],
    color="teal",
)
ax.set_title(f"Permutation importance on the test rounds ({FINAL})")
ax.set_xlabel("drop in ROC-AUC when the feature is shuffled")
plt.show()
with pd.option_context("display.float_format", lambda v: f"{v:.4f}"):
    display(importance_table.head(10))

# %%
# Partial dependence: the average prediction when one feature is changed
top_numeric = [f for f in importance_table.index if f in NUMERIC][:4]
fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
PartialDependenceDisplay.from_estimator(
    final_model,
    importance_rows[FEATURES],
    top_numeric,
    ax=axes,
    grid_resolution=40,
    percentiles=(0.01, 0.99),
)
fig.suptitle(f"Partial dependence of the predicted probability ({FINAL})", y=1.03)
plt.show()
last_five = test[test.minutes_left <= 5]
print(f"solved later with 5 minutes or less left: {last_five[TARGET].mean():.1%}")

# %%
# A second look: the coefficients of the logistic regression
logistic = final_models["Logistic regression"]
coefficients = pd.Series(
    logistic.named_steps["model"].coef_[0],
    index=logistic.named_steps["prep"].get_feature_names_out(),
)
coefficients.index = [name.split("__", 1)[1] for name in coefficients.index]
strongest = coefficients.sort_values(key=abs, ascending=False).head(15)
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.barh(
    strongest.index[::-1],
    strongest[::-1],
    color=np.where(strongest[::-1] > 0, "seagreen", "indianred"),
)
ax.axvline(0, color="black", lw=0.8)
ax.set_title("Logistic regression: 15 largest coefficients")
ax.set_xlabel("change in log-odds per standard deviation (or per category)")
plt.show()

# %% [markdown]
# **What drives the predictions.**
# - Time matters most by far, then the crowd recovery rate and the rating.
# - The prediction rises with the time left and with the crowd recovery rate, and the rating curve rises more
#   slowly above about 1,500.
# - The first partial dependence curve changes `frac_left` but leaves `minutes_left` as it is, so it starts
#   near 0.2 although only about 5% of the rejections in the last five minutes were recovered. Its shape can
#   be trusted, its values at the ends cannot.
# - The three largest coefficients of logistic regression are on the same three features. Its coefficient for
#   `minutes_left` is negative, most likely because that feature carries almost the same information as
#   `frac_left`.

# %% [markdown]
# ## 9. Export for the Streamlit app
#
# The app does not train anything. It loads the fitted final model, the modelling table and the
# result tables written here.

# %%
with open(MODELS / "final_model.pkl", "wb") as file:
    pickle.dump(final_model, file)

export = model_df.drop(columns="has_later_submission").copy()
for name in final_models:
    export[f"p_{name}"] = test_probability[name].reindex(export.index)
float_columns = export.select_dtypes("float64").columns
export[float_columns] = export[float_columns].astype("float32")  # save some space
export.to_parquet(PROCESSED / "attempts.parquet", index=False)

round_summary = round_stats.reset_index().merge(
    model_df.groupby("round_no")
    .agg(
        model_rows=(TARGET, "size"),
        solved_later=(TARGET, "mean"),
        model_contestants=("user_id", "nunique"),
    )
    .reset_index(),
    on="round_no",
    how="left",
)
round_summary["split"] = np.select(
    [
        round_summary.round_no < 4,
        round_summary.round_no <= TRAIN_END,
        round_summary.round_no <= VALID_END,
    ],
    ["history only", "train", "validation"],
    default="test",
)
tables_for_app = {
    "round_summary": round_summary,
    "verdict_by_testset": pd.crosstab(df.verdict, df.testset).reset_index(),
    "rounds_per_user": rounds_per_user.value_counts()
    .sort_index()
    .rename_axis("rounds")
    .reset_index(name="participants"),
    "cleaning_log": pd.DataFrame(cleaning_log),
    "feature_stats": feature_stats.reset_index(names="feature"),
    "correlation": correlation.reset_index(names="feature"),
    "cv_results": cv_results.assign(params=cv_results.params.map(str)),
    "metrics_validation": valid_metrics.reset_index(names="model"),
    "metrics_test": test_metrics.reset_index(names="model"),
    "importance": importance_table.reset_index(names="feature"),
}
for name, table in tables_for_app.items():
    table.to_csv(PROCESSED / f"{name}.csv", index=False)

metadata = {
    "final_model": FINAL,
    "threshold": THRESHOLD,
    "features": FEATURES,
    "numeric": NUMERIC,
    "log_features": LOG_FEATURES,
    "rounds": {
        "train": [4, TRAIN_END],
        "validation": [TRAIN_END + 1, VALID_END],
        "test": [VALID_END + 1, int(model_df.round_no.max())],
    },
    "rows": {
        "raw_submissions": len(submissions),
        **model_df.split.value_counts().to_dict(),
    },
    "test_metrics_final": evaluate(y_test, test_probability[FINAL], THRESHOLD),
}
with open(MODELS / "metadata.json", "w") as file:
    file.write(json.dumps(metadata, indent=2, default=float) + "\n")

# %% [markdown]
# ## 10. Summary
#
# 1. Whether a contestant recovers from a rejected submission can be predicted well from the situation at the
#    moment of the rejection: ROC-AUC 0.857 and 78% accuracy on five unseen rounds, against 65% accuracy for
#    always predicting "solved later".
# 2. The time left decides most of it. The contestant's rating and how the other contestants are doing on the
#    same problem add most of the rest. Details of the rejected submission add very little.
# 3. Gradient boosting and a small neural network are tied, and logistic regression is within 0.01. The choice
#    of algorithm matters little here.
# 4. Hyperparameter tuning moved the cross-validated ROC-AUC by less than 0.01 for every model.
