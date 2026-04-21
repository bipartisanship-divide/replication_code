# =============================================================================
# Online Appendix: Replication Code
# Dynamic Partisan Classification of Congressional Policy Topics
#
# Description:
#   This script classifies each of the 20 Comparative Agendas Project (CAP)
#   policy topics as partisan or non-partisan for each of the 26 Congresses
#   from the 93rd (1973-74) through the 118th (2023-24), yielding 520
#   congress x topic cells. Three prompting strategies are applied in parallel
#   to each cell, and final labels are determined by majority vote. The script
#   then evaluates classification reliability through inter-method agreement
#   (Cohen's kappa), classification stability (repeated-runs index), and
#   face validity (directional consistency with theoretical expectations).
#
# Input:
#   PAP_topics_1-21_codebook_2019_p5-64.csv
#     - topic_name : CAP topic label (e.g., "1. Macroeconomics")
#     - content    : codebook description of the topic
#
# Output (saved to base_path):
#   panel_partisan_by_congress.csv           -- full classification panel
#   panel_agreement_by_congress.csv          -- pairwise kappa by congress
#   panel_disagreement_by_congress.csv       -- disagreement cases
#   panel_stability_no_def_by_congress.csv   -- stability runs, no-def condition
#   panel_stability_researcher_by_congress.csv
#   panel_stability_llm_by_congress.csv
#   stability_overall_no_def.csv             -- topic-level stability summary
#   stability_overall_researcher_def.csv
#   stability_overall_llm_def.csv
#   panel_wide_majority_binary.csv           -- wide-format binary panel
#   panel_transitions.csv                    -- congress-to-congress transitions
#   agreement_summary_all_congresses.csv     -- aggregated kappa summary
#   face_validity_check.csv                  -- face validity results
#   panel_high_confidence_labels.csv         -- high-confidence cells only
#   partisan_labels_by_congress_topic.csv    -- final label table
#
# Requirements:
#   openai>=1.0, pandas, numpy, scikit-learn
#
# Note:
#   Set OPENAI_API_KEY as an environment variable before running.
#   N_STABILITY_RUNS = 3 produces 4,680 API calls total
#   (26 congresses x 3 conditions x 3 runs x 20 topics).
# =============================================================================

import os
import time
import re
import numpy as np
import pandas as pd
import openai
from sklearn.metrics import cohen_kappa_score

# =============================================================================
# 0. Configuration
# =============================================================================

openai.api_key = os.environ["OPENAI_API_KEY"]

N_STABILITY_RUNS = 3

base_path = "C:/research/gpt_prompt_classification/"

pd.set_option("display.max_rows", 500)
pd.set_option("display.max_columns", 500)
pd.set_option("display.width", 10000)
pd.set_option("display.float_format", lambda x: "%.4f" % x)

# =============================================================================
# 1. Data
# =============================================================================

topic_articles = pd.read_csv(
    base_path + "PAP_topics_1-21_codebook_2019_p5-64.csv"
)

# =============================================================================
# 2. Face Validity Anchors
#
# Each anchor specifies a topic, an early congress, a late congress, and an
# expected direction of change ('increase', 'decrease', or 'stable').
# Expected directions are derived from prior scholarship on congressional
# polarization (Carmines & Stimson, 1989; McCarty, Poole & Rosenthal, 2006).
#
#   Immigration   : bipartisan in 1970s -> strongly partisan by 2010s
#   Environment   : Nixon-era bipartisan EPA -> partisan after 1990s
#   Health        : relatively bipartisan pre-ACA -> partisan post-111th
#   Macroeconomics: perennially partisan (stable)
#   Science & Tech: perennially non-partisan (stable)
#   Defense       : Cold War bipartisan -> partisan post-Iraq War
# =============================================================================

FACE_VALIDITY_ANCHORS = [
    ("9. Immigration",                                93, 116, "increase"),
    ("7. Environment",                                93, 112, "increase"),
    ("3. Health",                                     93, 112, "increase"),
    ("1. Macroeconomics",                             93, 118, "stable"),
    ("17. Space, Science, Technology, and Communications", 93, 118, "stable"),
    ("16. Defense",                                   93, 108, "increase"),
]

# =============================================================================
# 3. Congress-Year Map (93rd-118th Congress)
# =============================================================================

congress_map = {
    93: 1973, 94: 1975, 95: 1977, 96: 1979,
    97: 1981, 98: 1983, 99: 1985, 100: 1987,
    101: 1989, 102: 1991, 103: 1993, 104: 1995,
    105: 1997, 106: 1999, 107: 2001, 108: 2003,
    109: 2005, 110: 2007, 111: 2009, 112: 2011,
    113: 2013, 114: 2015, 115: 2017, 116: 2019,
    117: 2021, 118: 2023,
}

# =============================================================================
# 4. Prompts and Definitions
# =============================================================================

# --- 4a. Researcher-authored definition (time-invariant conceptual anchor) ---

PARTISAN_DEF = """
A partisan congressional bill topic is a policy domain in which legislative conflict
is systematically organized along party lines.

Topics are considered partisan when legislation in that domain typically exhibits
one or more of the following characteristics:

- Consistent differences in policy preferences between the major political parties.
- Recurring partisan disagreement over the appropriate role of government in shaping
  economic or social outcomes.
- Legislative debates that frequently serve as signals of party ideology or partisan
  identity.
- Patterns in which sponsorship, support, or opposition tend to cluster strongly by
  party affiliation.

In contrast, non-partisan topics are policy domains in which legislative activity is
primarily organized around administrative governance, technical policy design, or broadly
shared policy goals rather than ideological conflict. In these domains, party alignment
is typically weaker and cross-party cooperation is more common.
"""

# --- 4b. Source material for LLM-generated definition ---

LLM_DEFINITION_SOURCE = """
We are developing a coding scheme to classify congressional bill topics as either
partisan or non-partisan.

A partisan topic is one in which legislative conflict tends to align systematically
with party divisions.

A non-partisan topic is one in which legislative activity is less driven by
party-based ideological conflict and more often involves administrative governance,
technical policy design, or broadly shared policy goals.

Your task is to derive an operational definition of a partisan congressional bill topic
that could be used by researchers to classify policy topics.

The definition should:
- Specify clear conceptual criteria.
- Distinguish partisan conflict from routine governance.
- Avoid referencing specific policy areas.
- Be usable for classifying congressional policy topics.
- Be written in 4 to 6 concise bullet points.
"""

# --- 4c. Congress-specific system prompts ---

def make_prompt_no_def(congress_number, year):
    """
    Minimal-framing prompt. Provides a brief partisan/non-partisan distinction
    and congress-specific temporal context; supplies no formal definition.
    """
    return f"""
We classify congressional bill topics as either partisan or non-partisan.

A partisan topic is one in which legislative conflict in the U.S. Congress is typically
structured along party lines.

A non-partisan topic is one in which legislative activity is less strongly organized by
party conflict and more often involves technical governance or broadly shared policy goals.

You are evaluating this classification specifically for the {congress_number}th U.S. Congress
(convened {year}, adjourned {year + 1}).

Before classifying, briefly consider what was true of this topic during that specific
period: the major party conflicts, legislative priorities, and political dynamics of the
{congress_number}th Congress. Then apply that context to your classification.
"""

def make_prompt_with_def(congress_number, year):
    """
    Definition-scaffolded prompt. Directs the model to apply the provided
    operational definition, while retaining congress-specific temporal context.
    """
    return f"""
We classify congressional bill topics as either partisan or non-partisan.
Please apply the provided operational definition to the topic description below.

You are evaluating this classification specifically for the {congress_number}th U.S. Congress
(convened {year}, adjourned {year + 1}).

Before classifying, briefly consider what was true of this topic during that specific
period: the major party conflicts, legislative priorities, and political dynamics of the
{congress_number}th Congress. Then apply that context to your classification.
"""

# --- 4d. Classification elicitation prompts ---

ELICIT_NO_DEF = """
Is the above bill topic partisan or non-partisan in the context of the Congress
specified above?

Answer first with exactly one of the following labels:
partisan
non-partisan

Then explain your reasoning in one sentence, referencing the specific political
context of that Congress if relevant.
"""

ELICIT_WITH_DEF = """
Using the provided definition, is the above bill topic partisan or non-partisan
in the context of the Congress specified above?

Answer first with exactly one of the following labels:
partisan
non-partisan

Then explain your reasoning in one sentence, referencing the specific political
context of that Congress if relevant.
"""

# =============================================================================
# 5. Core API Call
# =============================================================================

def call_api(meta_statement, definition, article, elicit_prompt,
             model="gpt-4o", temperature=0):
    """
    Constructs a multi-turn message sequence and calls the OpenAI Chat API.

    Parameters
    ----------
    meta_statement : str
        Congress-specific framing passed as the first user turn.
    definition : str or None
        Operational definition of partisan topics; omitted when None
        (no-definition condition).
    article : str
        Topic title and codebook description.
    elicit_prompt : str
        Final instruction requesting a partisan/non-partisan label.
    model : str
        OpenAI model identifier.
    temperature : float
        Sampling temperature; set to 0 for deterministic output.

    Returns
    -------
    openai.types.chat.ChatCompletionMessage
    """
    messages = [
        {"role": "system", "content": "You are a careful congressional topic classifier."},
        {"role": "user",   "content": meta_statement},
    ]
    if definition is not None:
        messages.append({"role": "user", "content": f"Read this definition carefully:\n{definition}"})
    messages.append({"role": "user", "content": f"Read this topic description carefully:\n{article}"})
    messages.append({"role": "user", "content": elicit_prompt})

    completion = openai.chat.completions.create(
        model=model,
        temperature=temperature,
        max_completion_tokens=1500,
        messages=messages,
    )
    return completion.choices[0].message

# =============================================================================
# 6. Label Parsing
# =============================================================================

def parse_label(message):
    """
    Extracts the partisan/non-partisan label from the model's raw response.

    The parser first checks for a label at the start of the response (preferred
    format), then falls back to a substring search. Responses that match neither
    pattern are flagged for manual inspection.

    Parameters
    ----------
    message : str or float
        Raw response content from the API.

    Returns
    -------
    tuple : (label, raw_text)
        label    -- 'partisan', 'non-partisan', or 'flag'
        raw_text -- original response string, or None if input is NaN
    """
    if pd.isna(message):
        return ("flag", None)
    text = str(message).strip()
    cleaned = text.lower().replace("**", "").strip()

    if re.match(r"^non[- ]?partisan\b", cleaned):
        return ("non-partisan", text)
    elif re.match(r"^partisan\b", cleaned):
        return ("partisan", text)
    if re.search(r"\bnon[- ]?partisan\b", cleaned):
        return ("non-partisan", text)
    elif re.search(r"\bpartisan\b", cleaned):
        return ("partisan", text)
    return ("flag", text)

# =============================================================================
# 7. LLM-Generated Definition
# =============================================================================

def generate_llm_definition(source_text, model="gpt-4o"):
    """
    Elicits an operational definition of partisan congressional bill topics
    from the model, given the source framing text. Called once before the
    main classification loop; the resulting definition is held constant
    across all congresses and topics.

    Parameters
    ----------
    source_text : str
        Background framing for the definition elicitation task.
    model : str
        OpenAI model identifier.

    Returns
    -------
    str : LLM-generated operational definition (4-6 bullet points).
    """
    elicit = """
Based on the material above, generate an operational definition of a partisan
congressional bill topic.

Requirements:
- Write 4 to 6 concise bullet points.
- Do not mention specific policy categories.
- Focus on general criteria that distinguish partisan conflict from non-partisan
  governance.
- Do not classify any topic yet.
"""
    while True:
        try:
            response = call_api(
                meta_statement="You are helping construct a neutral coding scheme "
                               "for classifying congressional policy topics.",
                definition=None,
                article=source_text,
                elicit_prompt=elicit,
                model=model,
                temperature=0,
            )
            return response.content
        except Exception as e:
            print(f"API error in generate_llm_definition: {e}. Retrying in 30s.")
            time.sleep(30)

# =============================================================================
# 8. Single-Pass Classification
# =============================================================================

def classify_topics(df, meta_statement, definition, elicit_prompt,
                    out_col, pred_col, reason_col,
                    model="gpt-4o", temperature=0):
    """
    Classifies all topics in df for a single congress x prompting-condition
    combination.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'topic_name' and 'content' columns.
    meta_statement : str
        Congress-specific framing (from make_prompt_no_def or
        make_prompt_with_def).
    definition : str or None
        Operational definition; None for the no-definition condition.
    elicit_prompt : str
        Final classification instruction (ELICIT_NO_DEF or ELICIT_WITH_DEF).
    out_col, pred_col, reason_col : str
        Column names for raw output, parsed label, and reasoning.

    Returns
    -------
    pd.DataFrame with three new columns appended.
    """
    df = df.copy()
    raw_outputs = []

    for i in range(len(df)):
        article = f"title: {df.iloc[i]['topic_name']}\ncontent: {df.iloc[i]['content']}"
        while True:
            try:
                response = call_api(
                    meta_statement=meta_statement,
                    definition=definition,
                    article=article,
                    elicit_prompt=elicit_prompt,
                    model=model,
                    temperature=temperature,
                )
                break
            except Exception as e:
                print(f"API error: {e}. Retrying in 30s.")
                time.sleep(30)
        raw_outputs.append(response)

    df[out_col] = [m.content for m in raw_outputs]
    parsed = df[out_col].apply(parse_label)
    df[pred_col]   = parsed.apply(lambda x: x[0])
    df[reason_col] = parsed.apply(lambda x: x[1])
    return df

# =============================================================================
# 9. Majority Vote
# =============================================================================

def majority_vote(labels):
    """
    Returns the plurality label across three prompting conditions.
    Ties (1 vs 1 with one flag) and all-flag cases return 'tie' or 'flag'.

    Parameters
    ----------
    labels : list of str
        Three labels, each 'partisan', 'non-partisan', or 'flag'.

    Returns
    -------
    str : 'partisan', 'non-partisan', 'tie', or 'flag'
    """
    valid = [x for x in labels if x in ("partisan", "non-partisan")]
    if not valid:
        return "flag"
    n_p  = valid.count("partisan")
    n_np = valid.count("non-partisan")
    if n_p  > n_np: return "partisan"
    if n_np > n_p:  return "non-partisan"
    return "tie"

# =============================================================================
# 10. Pairwise Inter-Method Agreement
# =============================================================================

def pairwise_agreement(df, col1, col2):
    """
    Computes raw percent agreement and Cohen's kappa between two classification
    columns, restricted to rows where both columns carry valid labels.

    Parameters
    ----------
    df : pd.DataFrame
    col1, col2 : str
        Column names of the two label series to compare.

    Returns
    -------
    dict with keys: col1, col2, n, raw_agreement, cohen_kappa
    """
    valid = df[
        df[col1].isin(("partisan", "non-partisan")) &
        df[col2].isin(("partisan", "non-partisan"))
    ]
    if valid.empty:
        return {"col1": col1, "col2": col2, "n": 0,
                "raw_agreement": np.nan, "cohen_kappa": np.nan}
    return {
        "col1": col1, "col2": col2, "n": len(valid),
        "raw_agreement": (valid[col1] == valid[col2]).mean(),
        "cohen_kappa": cohen_kappa_score(valid[col1], valid[col2]),
    }

# =============================================================================
# 11. Stability Test (Repeated Runs)
# =============================================================================

def run_stability_test(df, meta_statement, definition, elicit_prompt,
                       col_prefix, n_runs=N_STABILITY_RUNS,
                       model="gpt-4o", temperature=0):
    """
    Re-runs the classification n_runs times under the same prompting condition
    to assess label stability across API calls.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'topic_name' and 'content'.
    col_prefix : str
        Prefix for run-specific output columns
        (e.g., 'no_def' -> 'no_def_pred_run1', 'no_def_pred_run2', ...).
    n_runs : int
        Number of independent classification runs.

    Returns
    -------
    pd.DataFrame with columns {col_prefix}_output_runR and
    {col_prefix}_pred_runR for R in 1..n_runs.
    """
    out = df[["topic_name", "content"]].copy().reset_index(drop=True)

    for r in range(1, n_runs + 1):
        outputs, preds = [], []
        for i in range(len(df)):
            article = f"title: {df.iloc[i]['topic_name']}\ncontent: {df.iloc[i]['content']}"
            while True:
                try:
                    response = call_api(
                        meta_statement=meta_statement,
                        definition=definition,
                        article=article,
                        elicit_prompt=elicit_prompt,
                        model=model,
                        temperature=temperature,
                    )
                    break
                except Exception as e:
                    print(f"API error: {e}. Retrying in 30s.")
                    time.sleep(30)
            outputs.append(response.content)
            preds.append(parse_label(response.content)[0])
        out[f"{col_prefix}_output_run{r}"] = outputs
        out[f"{col_prefix}_pred_run{r}"]   = preds

    return out

def compute_stability_index(stab_df, col_prefix, n_runs=N_STABILITY_RUNS):
    """
    Computes the stability index for each topic as the modal ratio:
    (count of modal label) / n_runs. A value of 1.0 indicates that all runs
    produced the same label; 1/n_runs indicates maximum disagreement.

    Parameters
    ----------
    stab_df : pd.DataFrame
        Output of run_stability_test.
    col_prefix : str
        Column prefix used in run_stability_test.
    n_runs : int

    Returns
    -------
    pd.DataFrame with two new columns:
        {col_prefix}_stability  -- modal ratio in [1/n_runs, 1.0]
        {col_prefix}_modal_pred -- modal label ('partisan' or 'non-partisan')
    """
    pred_cols = [f"{col_prefix}_pred_run{r}" for r in range(1, n_runs + 1)]

    def modal_ratio(row):
        vals = [row[c] for c in pred_cols if row[c] in ("partisan", "non-partisan")]
        if not vals:
            return np.nan
        return max(vals.count("partisan"), vals.count("non-partisan")) / len(vals)

    def modal_label(row):
        vals = [row[c] for c in pred_cols if row[c] in ("partisan", "non-partisan")]
        if not vals:
            return "flag"
        return "partisan" if vals.count("partisan") >= vals.count("non-partisan") else "non-partisan"

    stab_df = stab_df.copy()
    stab_df[f"{col_prefix}_stability"]  = stab_df.apply(modal_ratio, axis=1)
    stab_df[f"{col_prefix}_modal_pred"] = stab_df.apply(modal_label, axis=1)
    return stab_df

# =============================================================================
# 12. Confidence Tier
# =============================================================================

def assign_confidence_tier(df):
    """
    Assigns a confidence tier to each congress x topic cell based on the
    number of prompting strategies that agree with the majority-vote label.

    Tier definitions:
      High   -- all three strategies agree (n_agree = 3)
      Medium -- two strategies agree       (n_agree = 2)
      Low    -- one strategy agrees        (n_agree = 1; arises from ties)

    Parameters
    ----------
    df : pd.DataFrame
        Must contain pred_no_def, pred_researcher_def, pred_llm_def,
        and pred_majority.

    Returns
    -------
    pd.DataFrame with 'n_methods_agree' and 'confidence_tier' appended.
    """
    df = df.copy()
    df["n_methods_agree"] = df.apply(
        lambda x: sum([
            x["pred_no_def"]         == x["pred_majority"],
            x["pred_researcher_def"] == x["pred_majority"],
            x["pred_llm_def"]        == x["pred_majority"],
        ]), axis=1,
    )
    df["confidence_tier"] = df["n_methods_agree"].map(
        {3: "high", 2: "medium", 1: "low"}
    )
    return df

# =============================================================================
# 13. Face Validity Check
# =============================================================================

def check_face_validity(panel, anchors):
    """
    Evaluates directional consistency of majority-vote classifications against
    theoretically expected trends at anchor congresses.

    For 'increase' anchors, the late congress prediction must be >= the early
    congress prediction (i.e., no less partisan). For 'stable' anchors, the
    two predictions must match exactly.

    Parameters
    ----------
    panel : pd.DataFrame
        Full classification panel with 'topic_name', 'congress',
        'pred_majority_binary', and 'confidence_tier'.
    anchors : list of tuples
        Each tuple: (topic_prefix, congress_early, congress_late, direction).

    Returns
    -------
    pd.DataFrame with one row per anchor and columns:
        topic, congress_early, congress_late, pred_early, pred_late,
        conf_early, conf_late, expected, consistent, note
    """
    results = []
    for topic_prefix, c_early, c_late, direction in anchors:
        mask = panel["topic_name"].str.startswith(topic_prefix[:8])
        early = panel[mask & (panel["congress"] == c_early)]
        late  = panel[mask & (panel["congress"] == c_late)]
        if early.empty or late.empty:
            continue

        p_early = early["pred_majority_binary"].values[0]
        p_late  = late["pred_majority_binary"].values[0]
        c_e     = early["confidence_tier"].values[0]
        c_l     = late["confidence_tier"].values[0]

        if direction == "increase":
            ok   = p_late >= p_early
            note = ("more partisan over time" if p_late > p_early else
                    ("already partisan throughout" if p_early == 1
                     else "did not increase — unexpected"))
        elif direction == "decrease":
            ok   = p_late <= p_early
            note = ("less partisan over time" if p_late < p_early else
                    ("already non-partisan throughout" if p_early == 0
                     else "did not decrease — unexpected"))
        else:
            ok   = p_late == p_early
            note = "stable as expected" if ok else "changed — unexpected"

        results.append({
            "topic": topic_prefix, "congress_early": c_early,
            "congress_late": c_late, "pred_early": p_early, "pred_late": p_late,
            "conf_early": c_e, "conf_late": c_l,
            "expected": direction, "consistent": ok, "note": note,
        })
    return pd.DataFrame(results)

# =============================================================================
# 14. Stability Summary
# =============================================================================

def summarize_stability(stab_panel, col_prefix):
    """
    Aggregates stability indices across congresses to produce a topic-level
    summary. The mean stability, minimum stability, and the proportion of
    congress x topic cells achieving full stability (index = 1.0) are reported.

    Parameters
    ----------
    stab_panel : pd.DataFrame
        Concatenated output of compute_stability_index across all congresses.
    col_prefix : str
        Column prefix (e.g., 'no_def', 'researcher_def', 'llm_def').

    Returns
    -------
    tuple : (cell-level DataFrame, topic-level summary DataFrame)
    """
    stab_col = f"{col_prefix}_stability"
    key_cols = ["congress", "year", "topic_name", stab_col, f"{col_prefix}_modal_pred"]
    summary  = stab_panel[[c for c in key_cols if c in stab_panel.columns]].copy()

    overall = (
        summary.groupby("topic_name")[stab_col]
        .agg(
            mean_stability="mean",
            min_stability="min",
            pct_fully_stable=lambda x: (x == 1.0).mean(),
        )
        .reset_index()
    )
    return summary, overall

# =============================================================================
# 15. Transition Detection
# =============================================================================

def detect_transitions(panel):
    """
    Identifies congress-to-congress classification transitions (0->1 or 1->0)
    in the majority-vote binary panel.

    Parameters
    ----------
    panel : pd.DataFrame
        Full classification panel with 'topic_name', 'congress', and
        'pred_majority_binary'.

    Returns
    -------
    pd.DataFrame with columns: congress, topic, flipped, direction
        direction -- 'became_partisan' or 'became_nonpartisan'
    """
    wide = (
        panel.sort_values(["topic_name", "congress"])
        .pivot(index="congress", columns="topic_name", values="pred_majority_binary")
    )
    flipped = wide.diff().abs()
    out = flipped[flipped > 0].stack().reset_index()
    out.columns = ["congress", "topic", "flipped"]

    def direction(row):
        loc = wide.index.get_loc(row["congress"])
        if loc == 0:
            return "unknown"
        prev = wide.index[loc - 1]
        if wide.loc[prev, row["topic"]] == 0:
            return "became_partisan"
        return "became_nonpartisan"

    out["direction"] = out.apply(direction, axis=1)
    return out, wide

# =============================================================================
# 16. Main Pipeline
# =============================================================================

# --- 16a. Generate LLM definition (once, before the congress loop) ----------

llm_definition = generate_llm_definition(LLM_DEFINITION_SOURCE)

# --- 16b. Congress loop ------------------------------------------------------

all_results, all_agreement, all_disagreement = [], [], []
all_stab_no_def, all_stab_researcher, all_stab_llm = [], [], []

for congress_num, start_year in congress_map.items():

    prompt_no_def   = make_prompt_no_def(congress_num, start_year)
    prompt_with_def = make_prompt_with_def(congress_num, start_year)

    df = topic_articles[["topic_name", "content"]].copy().reset_index(drop=True)

    # Condition 1: No definition
    df = classify_topics(df, prompt_no_def, None, ELICIT_NO_DEF,
                         "output_no_def", "pred_no_def", "reason_no_def")

    # Condition 2: Researcher-authored definition
    df = classify_topics(df, prompt_with_def, PARTISAN_DEF, ELICIT_WITH_DEF,
                         "output_researcher_def", "pred_researcher_def", "reason_researcher_def")

    # Condition 3: LLM-generated definition
    df = classify_topics(df, prompt_with_def, llm_definition, ELICIT_WITH_DEF,
                         "output_llm_def", "pred_llm_def", "reason_llm_def")

    # Majority vote and binary encoding
    df["pred_majority"] = df.apply(
        lambda x: majority_vote([x["pred_no_def"], x["pred_researcher_def"], x["pred_llm_def"]]),
        axis=1,
    )
    for col in ["pred_no_def", "pred_researcher_def", "pred_llm_def", "pred_majority"]:
        df[col + "_binary"] = (df[col] == "partisan").astype(int)

    # Confidence tier
    df = assign_confidence_tier(df)

    # Metadata
    df["llm_generated_definition"] = llm_definition
    df["congress"] = congress_num
    df["year"]     = start_year
    all_results.append(df)

    # Pairwise agreement
    agree_rows = [
        pairwise_agreement(df, "pred_no_def",         "pred_researcher_def"),
        pairwise_agreement(df, "pred_no_def",         "pred_llm_def"),
        pairwise_agreement(df, "pred_researcher_def", "pred_llm_def"),
    ]
    agree_df = pd.DataFrame(agree_rows)
    agree_df["congress"] = congress_num
    agree_df["year"]     = start_year
    all_agreement.append(agree_df)

    # Disagreement cases
    disagree = df[
        (df["pred_no_def"] != df["pred_researcher_def"]) |
        (df["pred_no_def"] != df["pred_llm_def"]) |
        (df["pred_researcher_def"] != df["pred_llm_def"])
    ].copy()
    disagree["congress"] = congress_num
    disagree["year"]     = start_year
    all_disagreement.append(disagree)

    # Stability tests
    stab_no_def = run_stability_test(df, prompt_no_def, None, ELICIT_NO_DEF, "no_def")
    stab_no_def = compute_stability_index(stab_no_def, "no_def")
    stab_no_def[["congress", "year"]] = congress_num, start_year
    all_stab_no_def.append(stab_no_def)

    stab_res = run_stability_test(df, prompt_with_def, PARTISAN_DEF, ELICIT_WITH_DEF, "researcher_def")
    stab_res = compute_stability_index(stab_res, "researcher_def")
    stab_res[["congress", "year"]] = congress_num, start_year
    all_stab_researcher.append(stab_res)

    stab_llm = run_stability_test(df, prompt_with_def, llm_definition, ELICIT_WITH_DEF, "llm_def")
    stab_llm = compute_stability_index(stab_llm, "llm_def")
    stab_llm[["congress", "year"]] = congress_num, start_year
    all_stab_llm.append(stab_llm)

# --- 16c. Combine panels -----------------------------------------------------

panel               = pd.concat(all_results,       ignore_index=True)
panel_agreement     = pd.concat(all_agreement,     ignore_index=True)
panel_disagreement  = pd.concat(all_disagreement,  ignore_index=True)
panel_stab_no_def   = pd.concat(all_stab_no_def,   ignore_index=True)
panel_stab_res      = pd.concat(all_stab_researcher, ignore_index=True)
panel_stab_llm      = pd.concat(all_stab_llm,      ignore_index=True)

# =============================================================================
# 17. Post-Estimation Diagnostics
# =============================================================================

# Stability summaries
_, stab_overall_no_def  = summarize_stability(panel_stab_no_def, "no_def")
_, stab_overall_res     = summarize_stability(panel_stab_res,    "researcher_def")
_, stab_overall_llm     = summarize_stability(panel_stab_llm,    "llm_def")

# Transition detection
transitions, wide_majority = detect_transitions(panel)

# Inter-method agreement summary (aggregated across congresses)
agreement_summary = (
    panel_agreement
    .groupby(["col1", "col2"])
    .agg(
        mean_kappa=("cohen_kappa", "mean"),
        min_kappa=("cohen_kappa", "min"),
        max_kappa=("cohen_kappa", "max"),
        mean_raw_agreement=("raw_agreement", "mean"),
    )
    .reset_index()
)

# Face validity
face_validity = check_face_validity(panel, FACE_VALIDITY_ANCHORS)
pass_rate     = face_validity["consistent"].mean()

# High-confidence panel (main analytical sample)
panel_high = panel[panel["confidence_tier"] == "high"].copy()

# =============================================================================
# 18. Save Outputs
# =============================================================================

panel.to_csv(base_path + "panel_partisan_by_congress.csv",             index=False)
panel_agreement.to_csv(base_path + "panel_agreement_by_congress.csv",  index=False)
panel_disagreement.to_csv(base_path + "panel_disagreement_by_congress.csv", index=False)
panel_stab_no_def.to_csv(base_path + "panel_stability_no_def_by_congress.csv",      index=False)
panel_stab_res.to_csv(base_path + "panel_stability_researcher_by_congress.csv",     index=False)
panel_stab_llm.to_csv(base_path + "panel_stability_llm_by_congress.csv",            index=False)
stab_overall_no_def.to_csv(base_path + "stability_overall_no_def.csv",              index=False)
stab_overall_res.to_csv(base_path + "stability_overall_researcher_def.csv",         index=False)
stab_overall_llm.to_csv(base_path + "stability_overall_llm_def.csv",                index=False)
wide_majority.to_csv(base_path + "panel_wide_majority_binary.csv")
transitions.to_csv(base_path + "panel_transitions.csv",                index=False)
agreement_summary.to_csv(base_path + "agreement_summary_all_congresses.csv",        index=False)
face_validity.to_csv(base_path + "face_validity_check.csv",            index=False)
panel_high.to_csv(base_path + "panel_high_confidence_labels.csv",      index=False)

(
    panel
    .sort_values(["congress", "topic_name"])
    [["congress", "topic_name", "pred_majority_binary", "pred_majority", "confidence_tier"]]
    .reset_index(drop=True)
    .to_csv(base_path + "partisan_labels_by_congress_topic.csv", index=False)
)