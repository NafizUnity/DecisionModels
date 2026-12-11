#!/usr/bin/env python3
"""The stage-2 prompt shared by the LLM picker (llm_picker.py --prompt stage2) and Drex (decision_eval.py build
--prompt stage2): the same tagged sections, the same text, each model in its own format (GeminiOps/cihi_stage2_plan.md).

  LLM:  system = SYSTEM_HEAD (+ RULE_STANDARDS when a block is shown) + OUTPUT_FORMAT
        user   = <note>, <coding_standards> (when shown), <entity>, <candidates> (JSON, the DM's order)
  Drex: context (state) = <note>, <coding_standards> (when shown), <entity>, the same text as the LLM's;
        question = QUESTION, or QUESTION_STANDARDS when a block is shown; options = the same codes and descriptions.

SYSTEM_HEAD and OUTPUT_FORMAT are the colleague's prompt (reviewed 2026-12-11) with: the two arrows lost in copying
restored, <note_excerpt> renamed <note> (the full-note runs are not excerpts; "the excerpt" -> "the note"), and the
title "Rules:" kept. RULE_STANDARDS is rule 5, added only for an entity shown a standards block (an entity without one
gets exactly its prompt in the run without standards). Standard library only.
"""
import re

SYSTEM_HEAD = """\
You are an expert ICD-10-CA medical coder. Assign the single most appropriate ICD-10-CA code to a clinical entity \
from a ranked candidate list.

Candidate Ranking & Default Behavior:
- Candidates are ranked by a coding model, most likely first.
- Keep rank 1 as your default when documentation is ambiguous or multiple candidates fit similarly well.
- Override rank 1 whenever another candidate clearly satisfies the rules below better.

Rules:
1. Select only from the list: Copy exactly one code verbatim from <candidates>. Never invent, alter, or reformat a code.
2. Code only the target entity: Code the condition named in <entity>. Use <note> to understand and disambiguate that \
condition; do not switch to a different condition or event mentioned in the note.
3. Preserve entity kind: Match what <entity> actually names.
   - Do not pick a symptom or abnormal-finding (R) code when a disease/disorder code fits <entity>.
   - Do not switch a disease/disorder entity to a history, status, screening, observation, or sequela code unless \
<entity> itself names one.
4. Match documented specificity for this condition:
   - Specific code: Use details documented for this condition in <entity> or <note> (such as type, anatomical site, \
acuity, severity, complication, or cause) to pick the matching specific code. Do not guess missing details, and do not \
mix in details belonging to a different condition (e.g., do not apply an infection's organism to an unrelated problem).
   - "Unspecified" code: If no extra detail is documented for this condition, pick the "unspecified" candidate (e.g., \
note only says "pneumonia" with no organism or type → "Pneumonia, unspecified").
   - "Other" / "Other specified" code: Pick this ONLY when a specific type is documented for this condition, but no \
candidate has a dedicated code for that type (e.g., note names a rare specific type of anemia that isn't listed in \
<candidates> → "Other specified anaemias", not "unspecified")."""

RULE_STANDARDS = """
5. Coding standards: <coding_standards> holds Canadian Coding Standards (CIHI) for some candidates, grouped by the \
level of the ICD-10-CA hierarchy they apply to. Rely on a standard when <entity> and <note> meet its conditions, even \
if rules 3-4 would point to another candidate. The standards were written for coding a whole hospital visit: ignore \
what they say about the main diagnosis (MRDx), diagnosis types, sequencing, and additional or optional codes. They \
never add codes: still pick from <candidates>."""

OUTPUT_FORMAT = """

Output Format:
Return a single raw JSON object (no markdown fences, no extra text) with exactly these keys:
- "Reason": 1-2 concise sentences explaining your choice. If overriding rank 1, cite the specific documented detail \
or rule that justifies the switch.
- "LLM_chosen_code": the exact ICD-10-CA code string copied from <candidates>."""

QUESTION = "Which ICD-10-CA code best matches the condition named in the entity? Use the note to understand that condition."
QUESTION_STANDARDS = ("Which ICD-10-CA code best matches the condition named in the entity? Use the note to understand "
                      "that condition, and the coding standards when their conditions are met.")


def system_prompt(with_standards: bool) -> str:
    return SYSTEM_HEAD + (RULE_STANDARDS if with_standards else "") + OUTPUT_FORMAT


def context(note: str, standards: str, entity: str) -> str:
    """The tagged sections both models read: the note, the standards block (only when there is one), the entity."""
    parts = [f"<note>\n{note}\n</note>"]
    if standards:
        parts.append(f"<coding_standards>\n{standards}\n</coding_standards>")
    parts.append(f"<entity>\n{entity}\n</entity>")
    return "\n\n".join(parts)


def user_prompt(note: str, standards: str, entity: str, candidates_json: str) -> str:
    return context(note, standards, entity) + f"\n\n<candidates>\n{candidates_json}\n</candidates>"


def question(with_standards: bool) -> str:
    return QUESTION_STANDARDS if with_standards else QUESTION


_CONTEXT = re.compile(r"<note>\n(.*?)\n</note>\n\n(?:<coding_standards>\n(.*?)\n</coding_standards>\n\n)?"
                      r"<entity>\n(.*?)\n</entity>(?:\n\n<candidates>\n|$)", re.S)


def parse_context(text: str):
    """(note, standards or "", entity) from a context() string (or a user prompt starting with one); None if it is
    not one. For the same-input check."""
    m = _CONTEXT.match(text)
    return (m.group(1), m.group(2) or "", m.group(3)) if m else None
