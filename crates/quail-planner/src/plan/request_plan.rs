use crate::constants::LABEL_PREFIX;
use crate::physical::{
    Asked, ModelCall, Node, PhysicalNode, PortRef, ScanAttributes, ValueExpression,
};
use crate::topology::{input_ports, port};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::context::PlanningContext;
use crate::error::{CompileError, Refusal};
use crate::expressions::asked_call;
use crate::expressions::{aliased_call, argument_alias, call_aliases};
use crate::operators::{Operators, SemanticColumn};
use crate::plan::graph::has_label;
use crate::plan::request_order::request_order;
use crate::plan::results::limit_node;
use crate::plan::validation::{has_score, is_score, score_projections};
use crate::pricing::search::label_calls;
use crate::prompts::lowering::{answer_ids, score_token_parts};
use crate::prompts::{join_label, prompt_layout, render_join_frame};

#[derive(Debug, Clone, Deserialize)]
pub struct RequestSettings {
    pub backend_name: String,
    pub filter_submission: String,
    pub join_submission: String,
    pub answer_submission: String,
    pub scores_labels: bool,
    #[serde(default)]
    pub decodes_labels: bool,
}

const SPECS: &str = "quail.baselines.nodes";

pub fn request_plan(
    found: &Operators,
    context: &PlanningContext,
    settings: &RequestSettings,
) -> Result<Value, CompileError> {
    let decides = context.model.role == "decision";
    if let Some(refusal) = refusal(found, context, settings, decides)? {
        return Ok(json!({"refusal": {
            "reasons": refusal.reasons, "constraint": refusal.constraint,
            "needed": refusal.needed, "available": refusal.available, "unit": refusal.unit,
        }}));
    }
    let order = request_order(found, context)?;
    let mut nodes: Vec<Value> = Vec::new();
    let mut input_refs: Vec<PortRef> = Vec::new();
    let aliases: Vec<String> = found.scans.iter().map(|scan| scan.alias.clone()).collect();
    for scan in &found.scans {
        let table = &order.tables[&scan.alias];
        let id = format!("scan:{}", scan.alias);
        nodes.push(node_value(PhysicalNode::Scan(Node {
            id: id.clone(),
            inputs: Vec::new(),
            attributes: ScanAttributes {
                alias: scan.alias.clone(),
                input_id: scan.alias.clone(),
                num_documents: table.num_documents,
                total_tokens: table.total_tokens,
                predicates: scan.predicates.clone(),
                expected_rows: (!scan.predicates.is_empty()).then_some(table.kept_documents as f64),
            },
        }))?);
        input_refs.push(port(&id, format!("rows:{}", scan.alias)));
    }
    for hash_join in &order.hash_joins {
        if let PhysicalNode::HashJoin(join) = hash_join {
            input_refs.push(port(
                &join.id,
                format!("pairs:{}", join.attributes.written_position),
            ));
        }
        nodes.push(node_value(hash_join.clone())?);
    }

    let first_anchor = order
        .join_sequence
        .first()
        .map(|(_, anchor)| anchor.clone());
    let filters = filter_specs(context, &aliases, found, &order.filter_orders, first_anchor)?;
    let scores = score_specs(context, found)?;
    let mut column_tests = Vec::new();
    for (alias, tests) in &found.column_filters {
        for test in tests.iter().filter(|test| test.labels.is_none()) {
            column_tests.push(spec(
                "RequestColumnTestSpec",
                json!({
                    "alias": alias, "position": test.position, "condition": test.condition,
                    "before_joins": test.before_joins,
                }),
            ));
        }
    }
    let classifies = classify_specs(context, found, decides)?;
    let joins = join_specs(context, found, &order.join_sequence)?;
    let extracts = answer_specs(context, &found.extracts, "RequestExtractSpec")?;
    let maps = answer_specs(context, &found.maps, "RequestMapSpec")?;

    let mut prompts = Vec::new();
    for spec in &filters {
        let alias = spec["alias"].as_str().unwrap_or_default();
        if let Some((_, predicates)) = found.filters.iter().find(|(found, _)| found == alias) {
            prompts.extend(
                predicates
                    .iter()
                    .map(|predicate| asked_call(&predicate.expression).prompt.as_ref().clone()),
            );
        }
    }
    prompts.extend(
        label_calls(found)
            .into_iter()
            .map(|(call, _)| call.prompt.as_ref().clone()),
    );
    for (position, _) in &order.join_sequence {
        let predicate = &found.joins[*position].predicate;
        if is_score(predicate) {
            continue;
        }
        prompts.push(asked_call(predicate).prompt.as_ref().clone());
    }
    let (preamble, preamble_text) = request_preamble(context, &prompts)?;

    let request_id = "request-model";
    nodes.push(json!({
        "type": "quail.request_execution",
        "id": request_id,
        "inputs": serde_json::to_value(input_ports(&input_refs)).map_err(json_error)?,
        "attributes": {
            "backend_name": settings.backend_name,
            "aliases": aliases,
            "preamble_token_ids": preamble,
            "preamble_text": preamble_text,
            "filters": filters, "joins": joins, "classifies": classifies,
            "extracts": extracts, "maps": maps, "scores": scores, "column_tests": column_tests,
        },
    }));
    let (results, root) = result_nodes(found, request_id, &aliases, &joins);
    for node in results {
        nodes.push(node_value(node)?);
    }

    let (true_ids, false_ids) = answer_ids(&context.prompt_model(), context.tokenizer)?;
    let mut plan_settings = json!({
        "filter_submission": settings.filter_submission,
        "join_submission": settings.join_submission,
        "answer_submission": settings.answer_submission,
        "true_ids": true_ids,
        "false_ids": false_ids,
        "order_rule": order.rule,
    });
    if decides {
        plan_settings["decision_offsets"] = json!(crate::prompts::lowering::answer_row_offsets(
            &context.prompt_model(),
            context.tokenizer
        )?);
    }
    Ok(json!({
        "graph": {"nodes": nodes, "root": serde_json::to_value(root).map_err(json_error)?},
        "settings": plan_settings,
    }))
}

fn json_error(error: serde_json::Error) -> CompileError {
    CompileError::new(error.to_string())
}

fn node_value(node: PhysicalNode) -> Result<Value, CompileError> {
    serde_json::to_value(node).map_err(json_error)
}

fn spec(name: &str, mut fields: Value) -> Value {
    fields["type"] = Value::from(format!("{SPECS}.{name}"));
    fields
}

fn refuse(reason: String, constraint: String, unit: &str) -> Option<Refusal> {
    Some(Refusal {
        reasons: vec![reason],
        constraint,
        needed: 1.0,
        available: 0.0,
        unit: unit.into(),
    })
}

fn extraction_refusal(
    context: &PlanningContext,
    function: &str,
) -> Result<Option<Refusal>, CompileError> {
    let model = &context.model;
    let reason =
        if matches!(model.role.as_str(), "reranker" | "decision") || model.canvas_tokens != 0 {
            format!(
                "{function} decodes the model's next tokens, which {} does not give",
                py_repr(&model.name)
            )
        } else if prompt_layout(&model.prompt_layout)?.read_end.is_some() {
            if function == "AI.EXTRACT" {
                return Ok(None);
            }
            format!(
                "{function} writes text, and {} answers only by scoring options",
                py_repr(&model.name)
            )
        } else {
            return Ok(None);
        };
    let kind = function.trim_start_matches("AI.").to_lowercase();
    Ok(refuse(
        reason,
        format!("unsupported_{kind}_query"),
        "queries",
    ))
}

fn refusal(
    found: &Operators,
    context: &PlanningContext,
    settings: &RequestSettings,
    decides: bool,
) -> Result<Option<Refusal>, CompileError> {
    let backend = &settings.backend_name;
    let scores = settings.scores_labels && context.model.canvas_tokens == 0 && !decides;
    let labels =
        (settings.decodes_labels || settings.scores_labels) && context.model.canvas_tokens == 0;
    if has_score(found) && !scores {
        return Ok(refuse(
            format!("AI.SCORE runs on the Quail backend only, not {backend}"),
            "score_needs_quail_backend".into(),
            "backends",
        ));
    }
    if !found.sae_features.is_empty() || context.model.has_sae() {
        return Ok(refuse(
            format!("AI.SAE_FEATURES runs on the Quail backend only, not {backend}"),
            "sae_features_needs_quail_backend".into(),
            "backends",
        ));
    }
    if found.columns().any(|column| column.precondition.is_some()) {
        return Ok(refuse(
            format!("a preconditioned AI column asks only some rows, which {backend} does not"),
            "precondition_needs_quail_backend".into(),
            "backends",
        ));
    }
    let mut ored = found.filters.iter().flat_map(|(_, predicates)| predicates);
    if ored.any(|predicate| {
        predicate.precondition.is_some()
            || predicate.alternative.is_some()
            || predicate.answer.is_some()
            || predicate.disjunction.is_some()
    }) {
        return Ok(refuse(
            format!("an AI filter in an OR runs on the Quail backend only, not {backend}"),
            "or_filter_needs_quail_backend".into(),
            "backends",
        ));
    }
    let has_extract = !found.extracts.is_empty();
    for (function, present) in [
        ("AI.EXTRACT", has_extract),
        ("AI.MAP", !found.maps.is_empty()),
    ] {
        if !present {
            continue;
        }
        let kind = function[3..].to_lowercase();
        let mut refusal = extraction_refusal(context, function)?;
        if refusal.is_none() && !labels {
            refusal = refuse(
                format!(
                    "{function} on {backend} decodes each answer as text, which its engine \
                     does not return for {}",
                    py_repr(&context.model.name)
                ),
                format!("{kind}_needs_quail_backend"),
                "backends",
            );
        }
        if refusal.is_some() {
            return Ok(refusal);
        }
    }
    if !scores
        && found.projection.columns.iter().any(|column| match column {
            crate::physical::Projected::Expression(expression) => {
                aliased_call(expression, &[]).is_some_and(|call| call.probabilities)
            }
            _ => false,
        })
    {
        return Ok(refuse(
            format!(
                "AI.CLASSIFY on {backend} decodes the label as text and has no probability for \
                 the others"
            ),
            "classify_probabilities_need_quail_backend".into(),
            "backends",
        ));
    }
    if has_label(found) && !(labels || decides) {
        return Ok(refuse(
            format!(
                "AI.CLASSIFY on {backend} decodes each answer as text, which its engine does not \
                 return for {}",
                py_repr(&context.model.name)
            ),
            "classify_needs_quail_backend".into(),
            "backends",
        ));
    }
    Ok(None)
}

fn filter_specs(
    context: &PlanningContext,
    aliases: &[String],
    found: &Operators,
    filter_orders: &std::collections::BTreeMap<String, Vec<usize>>,
    first_anchor: Option<String>,
) -> Result<Vec<Value>, CompileError> {
    let mut ordered: Vec<&String> = aliases.iter().collect();
    ordered.sort_by_key(|alias| Some((*alias).clone()) == first_anchor);
    let mut specs = Vec::new();
    for alias in ordered {
        let Some((_, predicates)) = found
            .filters
            .iter()
            .find(|(found, predicates)| found == alias && !predicates.is_empty())
        else {
            continue;
        };
        let positions = filter_orders.get(alias).cloned().unwrap_or_default();
        let mut questions = Vec::new();
        let mut texts = Vec::new();
        for position in &positions {
            let prompt = asked_call(&predicates[*position].expression)
                .prompt
                .as_ref();
            let question = context.lowered(prompt)?.tail_token_ids;
            if question.is_empty() {
                return Err(CompileError::new("filter prompts have no token ids"));
            }
            questions.push(question);
            if prompt.args.len() != 1 || !prompt.tail.starts_with("{0}") {
                return Err(CompileError::new(
                    "a filter prompt must start its tail with {0}",
                ));
            }
            texts.push(prompt.tail["{0}".len()..].to_string());
        }
        specs.push(spec(
            "RequestFilterSpec",
            json!({
                "alias": alias, "written_positions": positions,
                "negated": positions.iter().map(|&index| predicates[index].negated).collect::<Vec<_>>(),
                "question_token_ids": questions, "question_texts": texts,
            }),
        ));
    }
    Ok(specs)
}

fn pair_position(found: &Operators, aliases: &[String]) -> Option<usize> {
    found
        .joins
        .iter()
        .position(|join| {
            let read = call_aliases(asked_call(&join.predicate));
            read.len() == 2 && aliases.iter().all(|alias| read.contains(alias))
        })
        .or_else(|| found.key_join_position(aliases))
}

fn score_specs(context: &PlanningContext, found: &Operators) -> Result<Vec<Value>, CompileError> {
    let mut specs = Vec::new();
    let mut add = |call: &ModelCall,
                   output: &str,
                   above: bool,
                   position: Option<usize>,
                   condition: Option<&ValueExpression>|
     -> Result<(), CompileError> {
        let aliases = call_aliases(call);
        let parts = score_token_parts(&call.prompt, &context.prompt_model(), context.tokenizer)?;
        let (head, middle, tail) = match parts.as_slice() {
            [head, tail] => (head, &[][..], tail),
            [head, middle, tail] => (head, middle.as_slice(), tail),
            _ => return Err(CompileError::new("AI.SCORE needs one document or one pair")),
        };
        specs.push(spec(
            "RequestScoreSpec",
            json!({
                "alias": aliases[0], "partner": aliases.get(1), "output": output,
                "preamble_token_ids": head, "middle_token_ids": middle, "tail_token_ids": tail,
                "above_joins": above, "join_written_position": position, "condition": condition,
            }),
        ));
        Ok(())
    };
    for column in &found.scores {
        if call_aliases(&column.call).len() == 1 {
            add(&column.call, &column.name, column.above_joins, None, None)?;
        }
    }
    let mut pairs = score_projections(found);
    for column in &found.scores {
        if !pairs
            .iter()
            .any(|(_, call)| call.prompt == column.call.prompt)
        {
            pairs.push((column.name.clone(), column.call.clone()));
        }
    }
    for (position, join) in found.joins.iter().enumerate() {
        if let Asked::Compare(test) = &join.predicate {
            let output = pairs
                .iter()
                .position(|(_, call)| call.prompt == test.call.prompt)
                .map(|index| pairs.remove(index).0)
                .unwrap_or_else(|| format!("__score_join_{position}"));
            let mut condition = test.test.clone();
            if let ValueExpression::Value(expression) = &mut condition {
                for column in &mut expression.columns {
                    column.column = output.clone();
                }
            }
            add(&test.call, &output, false, Some(position), Some(&condition))?;
        }
    }
    for (output, call) in pairs {
        let aliases = call_aliases(&call);
        if aliases.len() == 2 {
            add(&call, &output, true, pair_position(found, &aliases), None)?;
        }
    }
    Ok(specs)
}

fn classify_specs(
    context: &PlanningContext,
    found: &Operators,
    decides: bool,
) -> Result<Vec<Value>, CompileError> {
    let mut specs = Vec::new();
    for (call, alias) in label_calls(found) {
        let call_aliases_found = call_aliases(&call);
        let lowered = context.lowered(&call.prompt)?;
        let mut pair = json!({"partner": null, "join_layout_token_ids": [],
            "join_written_position": null});
        if call_aliases_found.len() == 2 {
            let partner = call_aliases_found[1].clone();
            let part = |wanted: &str| {
                lowered
                    .label_token_ids
                    .iter()
                    .find(|(found, _, _)| found == wanted)
                    .map(|(_, label, frame)| (label.clone(), frame.clone()))
                    .unwrap_or_default()
            };
            let position = pair_position(found, &call_aliases_found);
            pair = json!({
                "partner": partner,
                "join_layout_token_ids": [part(&alias).1, part(&partner).0],
                "join_written_position": position,
            });
        }
        let column = found
            .classifies
            .iter()
            .find(|column| column.call == call)
            .ok_or_else(|| CompileError::new("a classification has no SemanticClassify"))?;
        let labels: Vec<String> = call
            .labels
            .as_array()
            .map(|labels| {
                labels
                    .iter()
                    .map(|label| label.as_str().unwrap_or_default().to_string())
                    .collect()
            })
            .unwrap_or_default();
        let label_token_ids = labels
            .iter()
            .map(|label| (context.tokenizer)(&format!("{LABEL_PREFIX}{label}")))
            .collect::<Result<Vec<_>, _>>()?;
        let tests: Vec<Value> = found
            .column_filters
            .iter()
            .filter(|(found, _)| *found == alias)
            .flat_map(|(_, tests)| tests)
            .filter(|test| test.call == call && test.labels.is_some())
            .map(|test| json!([test.position, test.labels]))
            .collect();
        let option_offsets = if decides {
            let lengths = call
                .prompt
                .tail_segments
                .iter()
                .map(|segment| (context.tokenizer)(segment).map(|ids| ids.len()))
                .collect::<Result<Vec<_>, _>>()?;
            let mut offsets: Vec<usize> = (1..lengths.len().saturating_sub(1))
                .map(|index| lengths[index + 1..].iter().sum())
                .collect();
            offsets.push(0);
            offsets
        } else {
            Vec::new()
        };
        let mut fields = json!({
            "alias": alias, "output": column.name, "tail_token_ids": lowered.tail_token_ids,
            "above_joins": column.above_joins, "probabilities": call.probabilities,
            "labels": labels, "label_token_ids": label_token_ids, "tests": tests,
            "option_offsets": option_offsets,
        });
        for (key, value) in pair.as_object().cloned().unwrap_or_default() {
            fields[key] = value;
        }
        specs.push(spec("RequestClassifySpec", fields));
    }
    Ok(specs)
}

fn join_specs(
    context: &PlanningContext,
    found: &Operators,
    sequence: &[(usize, String)],
) -> Result<Vec<Value>, CompileError> {
    let mut specs = Vec::new();
    for (position, anchor) in sequence {
        let join = &found.joins[*position];
        let call = asked_call(&join.predicate);
        if is_score(&join.predicate) {
            specs.push(spec(
                "RequestJoinSpec",
                json!({
                    "written_position": position, "aliases": call_aliases(call),
                    "outer_aliases": join.outer_aliases, "anchor": anchor,
                    "semantics": join.semantics, "selectivity": join.selectivity,
                    "label_token_ids": [], "frame_token_ids": [], "tail_token_ids": [],
                    "label_texts": [], "frame_texts": [], "tail_text": call.prompt.template,
                }),
            ));
            continue;
        }
        let lowered = context.lowered(&call.prompt)?;
        let prompt = &lowered.prompt;
        let aliases: Vec<String> = prompt.args.iter().map(argument_alias).collect();
        if lowered.label_token_ids.len() != aliases.len() || lowered.tail_token_ids.is_empty() {
            return Err(CompileError::new("join prompts have no token ids"));
        }
        let layout = prompt_layout("ai-if")?;
        let labels: Vec<Value> = lowered
            .label_token_ids
            .iter()
            .map(|(alias, label, _)| json!([alias, label]))
            .collect();
        let frames: Vec<Value> = lowered
            .label_token_ids
            .iter()
            .map(|(alias, _, frame)| json!([alias, frame]))
            .collect();
        let label_texts: Vec<Value> = aliases
            .iter()
            .enumerate()
            .map(|(index, alias)| json!([alias, join_label(index)]))
            .collect();
        let frame_texts: Vec<Value> = aliases
            .iter()
            .enumerate()
            .map(|(index, alias)| {
                json!([alias, render_join_frame(&prompt.template, index, &layout)])
            })
            .collect();
        specs.push(spec(
            "RequestJoinSpec",
            json!({
                "written_position": position, "aliases": aliases,
                "outer_aliases": join.outer_aliases, "anchor": anchor,
                "semantics": join.semantics, "selectivity": join.selectivity,
                "label_token_ids": labels, "frame_token_ids": frames,
                "tail_token_ids": lowered.tail_token_ids, "label_texts": label_texts,
                "frame_texts": frame_texts, "tail_text": prompt.tail,
            }),
        ));
    }
    Ok(specs)
}

fn answer_specs(
    context: &PlanningContext,
    columns: &[SemanticColumn],
    name: &str,
) -> Result<Vec<Value>, CompileError> {
    let mut specs = Vec::new();
    for column in columns {
        let call = &column.call;
        let lowered = context.lowered(&call.prompt)?;
        let mut fields = json!({
            "alias": call_aliases(call)[0], "output": column.name,
            "tail_token_ids": lowered.tail_token_ids,
            "tail_text": strip_placeholders(&call.prompt.tail),
            "preamble_token_ids": lowered.preamble_token_ids,
            "preamble_text": without_bos(&call.prompt.preamble, &context.model.bos_text),
            "max_answer_tokens": crate::constants::EXTRACT_MAX_ANSWER_TOKENS,
        });
        if name == "RequestExtractSpec" {
            fields["question"] = Value::from(call.question.clone());
        } else {
            fields["max_answer_tokens"] = Value::from(call.max_answer_tokens);
        }
        specs.push(spec(name, fields));
    }
    Ok(specs)
}

fn strip_placeholders(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('{') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        let digits = after.chars().take_while(char::is_ascii_digit).count();
        if digits > 0 && after[digits..].starts_with('}') {
            rest = &after[digits + 1..];
        } else {
            out.push('{');
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn without_bos(text: &str, bos_text: &str) -> String {
    if !bos_text.is_empty() && text.starts_with(bos_text) {
        text[bos_text.len()..].to_string()
    } else {
        text.to_string()
    }
}

fn request_preamble(
    context: &PlanningContext,
    prompts: &[crate::physical::Prompt],
) -> Result<(Vec<i64>, String), CompileError> {
    let mut preambles: Vec<Vec<i64>> = Vec::new();
    for prompt in prompts {
        let ids = context.lowered(prompt)?.preamble_token_ids;
        if !ids.is_empty() && !preambles.contains(&ids) {
            preambles.push(ids);
        }
    }
    if preambles.len() > 1 {
        return Err(CompileError::new(
            "request prompts have different preambles",
        ));
    }
    let mut texts: Vec<&String> = Vec::new();
    for prompt in prompts {
        if !texts.contains(&&prompt.preamble) {
            texts.push(&prompt.preamble);
        }
    }
    if texts.len() > 1 {
        return Err(CompileError::new(
            "request prompts have different preamble text",
        ));
    }
    let shared = format!(
        "{}{}",
        context.model.turn_prefix,
        prompt_layout("ai-if")?.document_label
    );
    let mut preamble = preambles.into_iter().next().unwrap_or_default();
    if preamble.is_empty() && !prompts.is_empty() {
        preamble = (context.tokenizer)(&shared)?;
    }
    let text = texts
        .first()
        .filter(|text| !text.is_empty())
        .map_or(shared.clone(), |text| (*text).clone());
    Ok((preamble, without_bos(&text, &context.model.bos_text)))
}

fn result_nodes(
    found: &Operators,
    request: &str,
    aliases: &[String],
    joins: &[Value],
) -> (Vec<PhysicalNode>, PortRef) {
    let full = joins.iter().find(|spec| spec["semantics"] == "full");
    let rows = match full {
        Some(spec) => port(
            request,
            format!(
                "join_answers:{}",
                spec["written_position"].as_i64().unwrap_or_default()
            ),
        ),
        None => port(request, format!("rows:{}", aliases[0])),
    };
    match limit_node(found, &rows) {
        Some(limit) => (vec![limit], port("limit", "rows")),
        None => (Vec::new(), rows),
    }
}

fn py_repr(text: &str) -> String {
    if text.contains('\'') && !text.contains('"') {
        format!("\"{text}\"")
    } else {
        format!("'{}'", text.replace('\\', "\\\\").replace('\'', "\\'"))
    }
}
