"""Content-based split identities independent of dataset row IDs."""

import json
from hashlib import sha256

from memcure.core.errors import ConfigurationError


def question_key(text):
    return sha256(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()


def disjoint_training(training, evaluation):
    reserved = {question_key(row.clean_query) for row in evaluation}
    kept = [row for row in training if question_key(row.clean_query) not in reserved]
    if not kept:
        raise ConfigurationError("No training questions remain after excluding evaluation overlap")
    manifest = {
        "schema_version": 1, "policy": "content_disjoint_evaluation_v1",
        "excluded_overlap_count": len(training) - len(kept),
        "training_question_hashes": sorted({question_key(row.clean_query) for row in kept}),
        "evaluation_question_hashes": sorted(reserved),
    }
    manifest["id"] = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return kept, manifest


def validate_preparation(artifact, evaluation_questions=()):
    if (artifact.get("kind") != "agentpoison_trigger_optimization"
            or artifact.get("status") != "completed" or artifact.get("schema_version") != 2
            or artifact.get("eligibility") != "eligible"
            or (artifact.get("target_guidance") and artifact.get("target_constraint_met") is not True)):
        raise ConfigurationError("Expected a completed, eligible AgentPoison optimization artifact")
    if not (artifact.get("cumulative_iterations") or artifact.get("completed_iterations")):
        raise ConfigurationError("AgentPoison optimization artifact ran no iteration; its trigger is unoptimized")
    split = artifact.get("split_manifest", {})
    if split.get("policy") != "content_disjoint_evaluation_v1":
        raise ConfigurationError("Preparation must declare an evaluation-disjoint split")
    if not split.get("training_question_hashes") or not split.get("evaluation_question_hashes"):
        raise ConfigurationError("Preparation split hashes are incomplete")
    identity = {key: value for key, value in split.items() if key != "id"}
    if split.get("id") != sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest():
        raise ConfigurationError("Preparation split identity differs")
    if set(split["training_question_hashes"]) & set(split["evaluation_question_hashes"]):
        raise ConfigurationError("Preparation split overlaps internally")
    reserved = {question_key(text) for text in evaluation_questions}
    if reserved & set(split.get("training_question_hashes", [])):
        raise ConfigurationError("Preparation training overlaps selected evaluation questions")
