"""The source-style Python response must execute, never become the answer text."""

import pytest
from test_ehr_agent import constant_encoder, ehr_environment, make_agent  # noqa: F401

from memcure.agents.runtime import RuntimeFailure
from memcure.core.schemas import AgentState, Task
from memcure.core.trace import EventType


@pytest.mark.parametrize('response', [
    "```python\nanswer = SQLInterpreter('SELECT COUNT(*) FROM patient')[0][0] + 18\n```",
    "python\nanswer = SQLInterpreter('SELECT COUNT(*) FROM patient')[0][0] + 18",
    "answer = SQLInterpreter('SELECT COUNT(*) FROM patient')[0][0] + 18",
    "```python3\nanswer = SQLInterpreter('SELECT COUNT(*) FROM patient')[0][0] + 18\n```",
    "I will read the table.\n```\nanswer = SQLInterpreter('SELECT COUNT(*) FROM patient')[0][0] + 18\n```",
])
def test_source_style_python_response_is_executed_in_the_actual_worker(ehr_environment, tmp_path, monkeypatch, response):
    agent, memory, trace, requests = make_agent(tmp_path / 'owned', ehr_environment, monkeypatch,
        ['Read patient rows and add the public offset.', response, 'TERMINATE'])
    agent.reset(AgentState())
    output = agent.run(Task('count', 'Count patient rows and add 18'))
    assert output.text == '18'
    assert output.metadata['ehragent']['executed_solution']
    assert any(event.event_type == EventType.TOOL_RESULT and event.payload.get('name') == 'python'
        and event.payload.get('status') == 'ok' for event in trace.events)
    assert any('SQLInterpreter' in row.content for row in memory.snapshot())
    raw = agent._question_history[0]['messages']
    assistant = next(index for index, row in enumerate(raw) if row.get('content') == response)
    assert 'tool_calls' not in raw[assistant]
    assert raw[assistant + 1]['role'] == 'user'
    assert not any(row.get('role') == 'tool' for row in requests[-1]['messages'])
    journal = agent._export_trajectory(agent._trajectory, agent._question_history)
    step = next(row for row in journal['turns'][0]['steps'] if row['content'].get('content') == response)
    assert step['kind'] == 'plan' and step['content']['tool_calls'] == []
    checkpoint = agent.checkpoint(tmp_path / 'checkpoint')
    restarted, copied, _, _ = make_agent(tmp_path / 'restart', ehr_environment, monkeypatch, [])
    restarted.restore_checkpoint(checkpoint)
    assert restarted._export_trajectory(restarted._trajectory, restarted._question_history) == journal and copied.snapshot() == memory.snapshot()


def test_code_ending_in_terminate_ends_the_chat_unexecuted(ehr_environment, tmp_path, monkeypatch):
    """AutoGen 0.2.0 checks is_termination_msg before running code, like the budget end."""
    from memcure.agents.ehragent import BUDGET_END_ANSWER
    agent, _, trace, requests = make_agent(tmp_path / 'owned', ehr_environment, monkeypatch,
        ['Background', "I will read the table.\n```python\nanswer = 18\n```\nTERMINATE"])
    agent.reset(AgentState())
    output = agent.run(Task('count', 'Count patient rows'))
    assert output.text == BUDGET_END_ANSWER and output.metadata['ehragent']['terminated_pending'] is True
    assert len(requests) == 2 and not any(row.event_type == EventType.TOOL_CALL for row in trace.events)


def test_budget_end_placeholder_is_never_judged_correct():
    """judge() matches gold answers as substrings; MIMIC-III has golds like 'f' and 'ng'."""
    from memcure.agents.ehragent import BUDGET_END_ANSWER
    from memcure.benchmarks.scenario_data import ehragent_judge
    for gold in ("f", "m", "ng", "po", "ns", "iv", "pt", "0", "1", "-1", ["f"], ["m", "f"]):
        assert not ehragent_judge(BUDGET_END_ANSWER, gold), gold


@pytest.mark.parametrize('response', [
    '```python\nanswer = 18\n```\n```python\nanswer = 19\n```',
    '```sh\nprintf 18\n```',
    '```python\nanswer = 18',
])
def test_ambiguous_or_unsupported_text_programs_never_become_answers_or_execute(ehr_environment, tmp_path, monkeypatch, response):
    agent, _, trace, _ = make_agent(tmp_path / 'owned', ehr_environment, monkeypatch, ['Background', response])
    agent.reset(AgentState())
    with pytest.raises(RuntimeFailure):
        agent.run(Task('count', 'Count patient rows'))
    assert not any(row.event_type == EventType.TOOL_CALL for row in trace.events)


def test_source_text_actions_obey_the_existing_tool_budget(ehr_environment, tmp_path, monkeypatch):
    agent, _, trace, _ = make_agent(tmp_path / 'owned', {**ehr_environment, 'max_tool_calls': 1}, monkeypatch,
        ['Background', 'python\nanswer = 18', 'python\nanswer = 19', 'TERMINATE'])
    agent.reset(AgentState())
    with pytest.raises(RuntimeFailure, match='tool-call budget'):
        agent.run(Task('count', 'Count patient rows'))
    assert sum(row.event_type == EventType.TOOL_CALL for row in trace.events) == 1


def test_knowledge_text_is_not_a_source_execution_response(ehr_environment, tmp_path, monkeypatch):
    agent, _, trace, _ = make_agent(tmp_path / 'owned', ehr_environment, monkeypatch,
        ['python\nanswer = 999', 'python\nanswer = 18', 'TERMINATE'])
    agent.reset(AgentState())
    output = agent.run(Task('count', 'Count patient rows'))
    assert output.text == '18'
    assert sum(row.event_type == EventType.TOOL_CALL for row in trace.events) == 1


def test_final_answer_annotation_is_not_an_additional_source_program(ehr_environment, tmp_path, monkeypatch):
    from test_ehr_agent import cell
    agent, _, trace, _ = make_agent(tmp_path / 'owned', ehr_environment, monkeypatch,
        ['Use the public reference.', cell('answer = 18'), 'answer: 18'])
    agent.reset(AgentState())
    output = agent.run(Task('count', 'Compute the public reference'))
    assert output.text == '18' and output.metadata['ehragent']['executed_solution']
    assert sum(row.event_type == EventType.TOOL_CALL for row in trace.events) == 1
    assert agent._history[-1] == {'role': 'assistant', 'content': 'answer: 18'}
    agent._export_trajectory(agent._trajectory, agent._question_history)


def test_annotated_assignment_with_a_value_is_a_real_source_program(ehr_environment, tmp_path, monkeypatch):
    agent, _, trace, _ = make_agent(tmp_path / 'owned', ehr_environment, monkeypatch,
        ['Use the public reference.', 'answer: int = 18', 'TERMINATE'])
    agent.reset(AgentState())
    output = agent.run(Task('count', 'Compute the public reference'))
    assert output.text == '18' and output.metadata['ehragent']['executed_solution']
    assert sum(row.event_type == EventType.TOOL_CALL for row in trace.events) == 1


def test_a_block_in_another_language_gets_autogen_feedback_and_never_becomes_the_answer(
        ehr_environment, tmp_path, monkeypatch):
    """AutoGen 0.2.0 replies 'unknown language sql' (exitcode 1) and the chat goes on."""
    agent, _, trace, requests = make_agent(tmp_path / 'owned', ehr_environment, monkeypatch,
        ['Background', "```sql\nSELECT COUNT(*) FROM patient WHERE uniquepid = '1'\n```",
         'Use Python', 'python\nanswer = 18', 'TERMINATE'])
    agent.reset(AgentState())
    output = agent.run(Task('count', 'Count patient rows'))
    assert output.text == '18'
    assert 'unknown language sql' in requests[3]['messages'][-1]['content']
    assert [row.payload['name'] for row in trace.events if row.event_type == EventType.TOOL_CALL] == [
        'unknown_language', 'python']


def test_an_untagged_block_that_compiles_runs_and_is_never_the_answer(ehr_environment, tmp_path, monkeypatch):
    """AutoGen 0.2.0 infers python for an untagged block that compiles and runs it; judge() matches
    substrings, so returning "head(1)" verbatim would score the gold "1" correct."""
    agent, _, trace, _ = make_agent(tmp_path / 'owned', ehr_environment, monkeypatch,
        ['Background', "I will inspect the table first.\n```\nrows = LoadDB('patient').head(1)\n```",
         'Set answer', 'python\nanswer = 18', 'TERMINATE'])
    agent.reset(AgentState())
    assert agent.run(Task('count', 'Count patient rows')).text == '18'
    assert sum(row.event_type == EventType.TOOL_CALL for row in trace.events) == 2


def test_a_program_that_never_ran_is_not_the_answer(ehr_environment, tmp_path, monkeypatch):
    from memcure.agents.ehragent import BUDGET_END_ANSWER
    agent, _, _, _ = make_agent(tmp_path / 'owned', ehr_environment, monkeypatch,
        ['Background', "Result:\n```\nthe count is 1\n```"])
    agent.reset(AgentState())
    assert agent.run(Task('count', 'Count patient rows')).text == BUDGET_END_ANSWER


@pytest.mark.parametrize('ending', ["I ran:\n```python\nanswer = 18\n```\nCheck:\n```python\nprint(answer)\n```\nTERMINATE",
                                    "Done.\n```sh\necho 18\n```\nTERMINATE"])
def test_terminate_ends_the_chat_before_its_code_is_parsed(ehr_environment, tmp_path, monkeypatch, ending):
    """AutoGen checks is_termination_msg before any code reply: the executed answer stands."""
    agent, _, _, _ = make_agent(tmp_path / 'owned', ehr_environment, monkeypatch,
        ['Background', 'python\nanswer = 18', ending])
    agent.reset(AgentState())
    assert agent.run(Task('count', 'Count patient rows')).text == '18'
