"""Generates eval/baselines/human_eval/build_form.gs: a self-contained
Google Apps Script that builds the human-evaluation Google Form for
explanation quality, with the 100 sampled items from sample.json baked
in as a literal JS array (no external fetch needed at runtime, no auth
scope beyond creating files in the user's own Drive).

Why a generated script instead of calling a Forms API directly: this
session has no Google Forms connector/tool, only Docs/Sheets/Slides.
Apps Script's FormApp service, run once by the user in script.google.com,
is the practical way to get the same result without one.

Rubric is Correctness / Completeness / Clarity / Groundedness (not the
Faithfulness/Clarity/Groundedness of the first version, and not the
Correctness/Completeness/Clarity/Usefulness of an external review this
was revised against) -- Completeness was a genuine gap in the first
version (an explanation can be correct and grounded while still omitting
the real reason), so it's kept; Usefulness was dropped as likely
redundant with Clarity+Completeness combined; Groundedness is kept
despite the external review dropping it, since these explanations are
full of specific numeric claims (node capacities, utilization, latency
figures) an LLM can get wrong independently of whether the final
decision happens to be right -- exactly the failure mode the system
context block below is there to let annotators catch.

Each item's help text also includes a system-context block (pre-change
service demands, node capacities/usage, flow paths, and the independent
verifier's feasibility verdict) computed by sample_explanations.py from
the real system model -- never from the model's own explanation text --
so annotators can check the explanation's specific numeric claims against
ground truth, not just whether it sounds plausible. Deliberately excludes
any verdict on whether the decision itself was "correct" (e.g. whether it
matches the reference decision), to avoid anchoring the annotator's
rating of the explanation.

Usage (from the project root):
    venv/bin/python3 eval/baselines/human_eval/build_form_gs.py
Then: open https://script.google.com, paste the output file's content
into a new project, and run buildForm() once.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
items = json.load(open(HERE / "sample.json"))
for it in items:
    it.pop("_gt_decision", None)
    it["context"].pop("verifier_matches_reference", None)
items_json = json.dumps(items, ensure_ascii=False, indent=2)

RUBRIC = """\
Rate each explanation on four dimensions, each on a 1-5 scale:

1. Correctness -- is the explanation factually consistent with the constraints, \
the decision, and the placement actually obtained? (1 = contradicts them, \
5 = fully consistent)
2. Completeness -- does it contain the essential information needed to justify \
the decision (which constraint triggered it, what changed)? (1 = missing the key \
reason, 5 = nothing essential is missing)
3. Clarity -- is it understandable and free of ambiguity for someone operating \
the system? (1 = confusing, 5 = very clear)
4. Groundedness -- does it stick to real facts (services, numbers, node names) \
given in the intent, the decision, and the system context below, without \
inventing or misstating any of them? (1 = contains fabricated or wrong figures, \
5 = every specific claim checks out)

Use the "System context" block under each explanation to verify Correctness and \
Groundedness against the real system state -- it is computed independently of \
the model and is not itself a verdict on the explanation.

Please answer independently -- do not discuss your ratings with the other \
annotator until both of you have submitted the form."""


def format_context_js() -> str:
    # Returned as a JS function (not pre-rendered in Python) so it runs once
    # per item inside Apps Script, operating on the embedded ITEMS objects.
    return """\
function formatContext(ctx) {
  var lines = ['System context (independently computed from the real system model, not from the model\\'s own text):'];
  for (var j = 0; j < ctx.requirements.length; j++) {
    var r = ctx.requirements[j];
    lines.push('- ' + r.service + ': ' + r.kpi + ' ' + r.comparator + ' ' + r.requested_value + ' ' + r.unit +
      ' (was ' + r.baseline_value + ' ' + r.unit + ')');
  }
  for (var j = 0; j < ctx.flows.length; j++) {
    var f = ctx.flows[j];
    lines.push('- ' + f.flow + ' latency ' + f.comparator + ' ' + f.requested_value + ' ' + f.unit +
      ' (was ' + f.baseline_value + ' ' + f.unit + '), path: ' + f.services.join(' -> '));
  }
  for (var j = 0; j < ctx.placement.length; j++) {
    var p = ctx.placement[j];
    lines.push('- ' + p.service + ' hosted on: ' + p.before + (p.after !== p.before ? (' -> ' + p.after) : ' (unchanged)'));
  }
  for (var j = 0; j < ctx.nodes.length; j++) {
    var n = ctx.nodes[j];
    lines.push('- Node ' + n.node + ': CPU ' + n.cpu_used_before + '/' + n.cpu_capacity + ' vCPU used before the change, RAM ' +
      n.ram_used_before + '/' + n.ram_capacity + ' GB used before the change');
  }
  lines.push('- Independent verifier: the placement actually produced is ' + (ctx.verifier_valid ? 'FEASIBLE' : 'NOT FEASIBLE') + ' against the real system model.');
  return lines.join('\\n');
}
"""


SCRIPT = f"""/**
 * Builds the explanation-quality human evaluation form (100 items,
 * stratified by decision class) and a linked response spreadsheet.
 * Generated by eval/baselines/human_eval/build_form_gs.py -- do not hand
 * edit the ITEMS array below, regenerate it instead if the sample changes.
 *
 * Usage: paste this whole file into a new Apps Script project
 * (https://script.google.com -> New project), then select and run
 * buildForm() once. On first run Google will ask you to authorize the
 * script to create files in your own Drive -- that's expected, it only
 * touches files it creates itself.
 */

var ITEMS = {items_json};

var RUBRIC_TEXT = {json.dumps(RUBRIC, ensure_ascii=False)};

{format_context_js()}

function buildForm() {{
  var form = FormApp.create('Explanation Quality Annotation');
  form.setDescription(
    'You will see ' + ITEMS.length + ' (intent, decision, explanation, system context) sets ' +
    'produced by an LLM-based service-reconfiguration assistant. ' + RUBRIC_TEXT
  );
  form.setIsQuiz(false);
  form.setCollectEmail(false);
  form.setShowLinkToRespondAgain(false);

  var idItem = form.addTextItem();
  idItem.setTitle('Your annotator ID')
        .setHelpText('A short name or initials, e.g. "A" or your first name. Used only to tell the two annotators apart in the results, not shared with the other annotator.')
        .setRequired(true);

  for (var i = 0; i < ITEMS.length; i++) {{
    var it = ITEMS[i];
    form.addPageBreakItem().setTitle('Item ' + (i + 1) + ' / ' + ITEMS.length);
    var header = form.addSectionHeaderItem();
    header.setTitle('Item ' + (i + 1) + ' / ' + ITEMS.length + '  --  ' + it.id);
    header.setHelpText(
      'Intent:\\n' + it.intent + '\\n\\n' +
      'Decision taken by the system:\\n' + it.decision + '\\n\\n' +
      'Explanation given to the user:\\n' + it.explanation + '\\n\\n' +
      formatContext(it.context)
    );

    form.addScaleItem().setTitle('Correctness (1-5)').setBounds(1, 5)
        .setLabels('1 = contradicts the facts', '5 = fully consistent').setRequired(true);
    form.addScaleItem().setTitle('Completeness (1-5)').setBounds(1, 5)
        .setLabels('1 = missing the key reason', '5 = nothing essential missing').setRequired(true);
    form.addScaleItem().setTitle('Clarity (1-5)').setBounds(1, 5)
        .setLabels('1 = confusing', '5 = very clear').setRequired(true);
    form.addScaleItem().setTitle('Groundedness (1-5)').setBounds(1, 5)
        .setLabels('1 = fabricated/wrong figures', '5 = every claim checks out').setRequired(true);
  }}

  form.setConfirmationMessage('Thank you -- your ratings have been recorded.');

  var ss = SpreadsheetApp.create('Explanation Annotation Responses');
  form.setDestination(FormApp.DestinationType.SPREADSHEET, ss.getId());

  Logger.log('Form (share this link with both annotators): ' + form.getPublishedUrl());
  Logger.log('Editor link (keep private, this is how you see responses): ' + form.getEditUrl());
  Logger.log('Responses spreadsheet (private, do not share with annotators): ' + ss.getUrl());
}}
"""

out_path = HERE / "build_form.gs"
out_path.write_text(SCRIPT)
print(f"Saved: {out_path} ({len(SCRIPT)} bytes, {len(items)} items)")
