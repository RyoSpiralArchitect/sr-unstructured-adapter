-- A zero-change frontier has no step rows. Keep the trial itself.
SELECT scenario_id, trial_no, changes, ready_utc, elapsed_us / 60000000.0 AS minutes,
       peak_minutes, impact_count, total_minutes,
       json_extract(detail_json, '$.changes') AS action_ids
FROM trial WHERE on_frontier = 1
ORDER BY scenario_id, changes, elapsed_us, trial_no;

-- Which approved alternatives minimise count but lose on other costs?
SELECT scenario_id, trial_no, json_extract(detail_json, '$.changes') AS action_ids
FROM trial WHERE minimum_count_plan = 1 AND on_frontier = 0
ORDER BY scenario_id, trial_no;

-- Inspect the actor and the impact path inputs independently. Joining both
-- at trial grain and summing minutes would overcount multi-target plans.
SELECT a.scenario_id, a.trial_no, a.actor_id, a.minutes
FROM actor_load a JOIN trial t USING (scenario_id, trial_no)
WHERE t.on_frontier = 1 AND a.scenario_id = 'jp-decline' ORDER BY 1,2,3;

SELECT i.scenario_id, i.trial_no, t.outcome, i.target_id
FROM impact i JOIN trial t USING (scenario_id, trial_no)
WHERE i.scenario_id = 'uk-amend' AND t.changes = 1 ORDER BY 1,2,4;

-- A text-free fixture gives locators only. --sources supplies the lead-in
-- and original text runs for each referenced provision.
SELECT e.scenario_id, e.evidence_id, json_extract(r.record_json, '$.source.url') AS source,
       json_extract(r.record_json, '$.context') AS parent_text,
       json_extract(r.record_json, '$.lines') AS text_runs
FROM scenario_evidence e JOIN evidence r USING (evidence_id)
WHERE e.scenario_id IN ('jp-repeat','uk-amend') ORDER BY 1,2;

-- A coverage contradiction may leave zero trials. Structural skips
-- include uncovered branches and branches dominated before replay.
SELECT s.scenario_id, s.status, s.compatible_sets, COUNT(t.trial_no) AS trials,
       COALESCE(SUM(t.pruned), 0) AS trial_skips,
       s.pruned - COALESCE(SUM(t.pruned), 0) AS structural_skips, s.unchecked
FROM scenario s LEFT JOIN trial t USING (scenario_id)
GROUP BY s.scenario_id ORDER BY 1;
