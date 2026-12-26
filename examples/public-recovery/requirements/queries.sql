-- These read-only statements use the combined recovery study. Count once per scenario.
SELECT applicable, COUNT(*) AS cases, SUM(same_search) AS identical_searches,
       SUM(same_needs) AS identical_needs, SUM(same_options) AS identical_options,
       SUM(same_impact) AS identical_impacts, SUM(same_gates) AS identical_gates
FROM study_control GROUP BY applicable ORDER BY applicable;

-- Both columns describe the same set of offered actions under frozen host assumptions.
SELECT predicate, SUM(expected) AS human, SUM(observed) AS reconstructed,
       SUM(observed * expected) AS matched
FROM study_condition GROUP BY predicate ORDER BY predicate;

-- Do not hide differing needs behind a matching decision to hold the case.
SELECT scenario_id, predicate, subject, object, expected, observed
FROM study_condition WHERE expected <> observed ORDER BY scenario_id, predicate, subject, object;

-- Inspect possible assignment errors without changing the score.
SELECT d.run_id, d.field, r.subject AS expected_subject, c.subject AS observed_subject,
       r.predicate, r.object, c.claim_no, c.unit_id, u.locator_json, c.quote
FROM study_difference d JOIN study_expected r
  ON d.run_id=r.run_id AND d.reference_no=r.reference_no
JOIN req_claim c ON d.run_id=c.run_id AND d.claim_no=c.claim_no
JOIN req_unit u ON c.run_id=u.run_id AND c.unit_id=u.unit_id
WHERE d.run_id LIKE 'scoped.%' ORDER BY d.run_id, d.reference_no, d.claim_no;

-- Compare elapsed time, peak actor workload, count and impact for one scenario.
SELECT p.plan_no, p.changes, p.elapsed_us / 60000000 AS minutes_to_ready,
       p.peak_minutes, p.impact_count, s.action_id, s.actor_id, s.starts_at, s.latest_finish
FROM sched_plan p JOIN sched_step s ON p.name=s.name AND p.plan_no=s.plan_no
WHERE p.name='jp-overlap' AND p.on_frontier=1
ORDER BY p.elapsed_us, s.starts_at, s.action_id;

-- Join selected actions to the actual statements for their direct impacts.
SELECT s.plan_no, s.action_id, c.object AS impact, d.layer, u.document,
       d.source_sha256, u.locator_json, c.run_id, c.claim_no, c.quote
FROM sched_step s JOIN study_schedule j ON j.name=s.name
JOIN study_case_claim l ON l.scenario_id=j.scenario_id AND l.role='instruction'
JOIN req_claim c ON l.run_id=c.run_id AND l.claim_no=c.claim_no
JOIN req_unit u ON c.run_id=u.run_id AND c.unit_id=u.unit_id
JOIN req_document d ON u.run_id=d.run_id AND u.document=d.document
WHERE s.name='jp-overlap' AND c.predicate='affects' AND c.subject=s.action_id
ORDER BY s.plan_no, s.action_id, c.claim_no;

-- The carrier award and the affected lot play different roles.
SELECT l.scenario_id, c.subject, c.predicate, c.object, d.layer, u.document, u.locator_json, c.quote
FROM study_case_claim l JOIN req_claim c ON l.run_id=c.run_id AND l.claim_no=c.claim_no
JOIN req_unit u ON c.run_id=u.run_id AND c.unit_id=u.unit_id
JOIN req_document d ON u.run_id=d.run_id AND u.document=d.document
WHERE l.scenario_id='uk-amend' AND l.role='source' AND c.predicate IN ('carries','affects')
ORDER BY c.run_id, c.claim_no;

-- Code-point offsets start at zero and exclude the end.
SELECT COUNT(*) AS checked_quotes,
       SUM(CASE WHEN c.quote=substr(u.passage,c.start_cp+1,c.end_cp-c.start_cp) THEN 1 ELSE 0 END) AS exact_quotes
FROM req_claim c JOIN req_unit u ON c.run_id=u.run_id AND c.unit_id=u.unit_id;
