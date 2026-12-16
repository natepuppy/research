-- Held-out 2024-25 games for the preregistered test (PREREGISTRATION_2026-27.md).
-- Views only: nothing is copied or changed in schemas games, league or s2425.
-- Held out = every 2024-25 game not in results/exploit/s2425_sample_153_game_ids.txt.
BEGIN;
DROP SCHEMA IF EXISTS h2425 CASCADE;
CREATE SCHEMA h2425;
CREATE TABLE h2425.sample153 (game_id text PRIMARY KEY);
INSERT INTO h2425.sample153 VALUES
  ('0022400005'),  ('0022400009'),  ('0022400017'),  ('0022400026'),  ('0022400030'),  ('0022400042'),  ('0022400055'),  ('0022400061'),  ('0022400062'),  ('0022400069'),  ('0022400077'),  ('0022400085'),  ('0022400093'),  ('0022400101'),  ('0022400109'),  ('0022400117'),  ('0022400125'),  ('0022400133'),  ('0022400141'),  ('0022400149'),  ('0022400157'),  ('0022400165'),  ('0022400173'),  ('0022400181'),  ('0022400189'),  ('0022400197'),  ('0022400205'),  ('0022400213'),  ('0022400221'),  ('0022400233'),  ('0022400241'),  ('0022400249'),  ('0022400259'),  ('0022400267'),  ('0022400275'),  ('0022400283'),  ('0022400286'),  ('0022400294'),  ('0022400300'),  ('0022400308'),  ('0022400316'),  ('0022400321'),  ('0022400329'),  ('0022400337'),  ('0022400345'),  ('0022400353'),  ('0022400363'),  ('0022400371'),  ('0022400379'),  ('0022400387'),  ('0022400395'),  ('0022400403'),  ('0022400411'),  ('0022400419'),  ('0022400427'),  ('0022400435'),  ('0022400443'),  ('0022400451'),  ('0022400459'),  ('0022400467'),  ('0022400475'),  ('0022400483'),  ('0022400491'),  ('0022400499'),  ('0022400507'),  ('0022400515'),  ('0022400523'),  ('0022400533'),  ('0022400543'),  ('0022400551'),  ('0022400559'),  ('0022400567'),  ('0022400575'),  ('0022400583'),  ('0022400591'),  ('0022400599'),  ('0022400606'),  ('0022400615'),  ('0022400624'),  ('0022400632'),  ('0022400640'),  ('0022400648'),  ('0022400656'),  ('0022400663'),  ('0022400671'),  ('0022400679'),  ('0022400687'),  ('0022400695'),  ('0022400703'),  ('0022400711'),  ('0022400719'),  ('0022400727'),  ('0022400735'),  ('0022400743'),  ('0022400751'),  ('0022400759'),  ('0022400766'),  ('0022400775'),  ('0022400783'),  ('0022400789'),  ('0022400797'),  ('0022400805'),  ('0022400813'),  ('0022400821'),  ('0022400829'),  ('0022400837'),  ('0022400845'),  ('0022400853'),  ('0022400861'),  ('0022400869'),  ('0022400877'),  ('0022400893'),  ('0022400901'),  ('0022400908'),  ('0022400916'),  ('0022400924'),  ('0022400932'),  ('0022400940'),  ('0022400949'),  ('0022400957'),  ('0022400964'),  ('0022400972'),  ('0022400979'),  ('0022400987'),  ('0022400997'),  ('0022401003'),  ('0022401011'),  ('0022401020'),  ('0022401028'),  ('0022401036'),  ('0022401044'),  ('0022401052'),  ('0022401060'),  ('0022401068'),  ('0022401076'),  ('0022401092'),  ('0022401099'),  ('0022401107'),  ('0022401115'),  ('0022401123'),  ('0022401131'),  ('0022401138'),  ('0022401147'),  ('0022401155'),  ('0022401164'),  ('0022401171'),  ('0022401179'),  ('0022401187'),  ('0022401195'),  ('0022401203'),  ('0022401210'),  ('0022401216'),  ('0022401222')
;
CREATE VIEW h2425.pbp AS SELECT * FROM s2425.pbp WHERE game_id NOT IN (SELECT game_id FROM h2425.sample153);
CREATE VIEW h2425.box_tracking_player AS SELECT * FROM s2425.box_tracking_player WHERE game_id NOT IN (SELECT game_id FROM h2425.sample153);
CREATE VIEW h2425.box_tracking_team AS SELECT * FROM s2425.box_tracking_team WHERE game_id NOT IN (SELECT game_id FROM h2425.sample153);
CREATE VIEW h2425.box_misc_team AS SELECT * FROM s2425.box_misc_team WHERE game_id NOT IN (SELECT game_id FROM h2425.sample153);
CREATE VIEW h2425.box_misc_player AS SELECT * FROM s2425.box_misc_player WHERE game_id NOT IN (SELECT game_id FROM h2425.sample153);
CREATE VIEW h2425.box_traditional_team_0 AS SELECT * FROM s2425.box_traditional_team_0 WHERE game_id NOT IN (SELECT game_id FROM h2425.sample153);
CREATE VIEW h2425.box_traditional_team_1 AS SELECT * FROM s2425.box_traditional_team_1 WHERE game_id NOT IN (SELECT game_id FROM h2425.sample153);
CREATE VIEW h2425.box_traditional_player AS SELECT * FROM s2425.box_traditional_player WHERE game_id NOT IN (SELECT game_id FROM h2425.sample153);
CREATE VIEW h2425.box_advanced_team AS SELECT * FROM s2425.box_advanced_team WHERE game_id NOT IN (SELECT game_id FROM h2425.sample153);
CREATE VIEW h2425.box_advanced_player AS SELECT * FROM s2425.box_advanced_player WHERE game_id NOT IN (SELECT game_id FROM h2425.sample153);
CREATE VIEW h2425.loaded AS SELECT name AS game_id, NULL::jsonb AS detail, loaded_at FROM s2425.loaded WHERE name ~ '^[0-9]{10}$' AND name NOT IN (SELECT game_id FROM h2425.sample153);
-- season-level tables: same columns, 2024-25 values
CREATE VIEW h2425.rosters AS SELECT * FROM s2425.rosters;
CREATE VIEW h2425.team_advanced_regular_season AS SELECT * FROM s2425.team_advanced;
CREATE VIEW h2425.team_misc_regular_season AS SELECT * FROM s2425.team_misc;
CREATE VIEW h2425.tracking_rebounding_team_regular_season AS SELECT * FROM s2425.tracking_rebounding;
CREATE VIEW h2425.game_log_team_regular_season AS SELECT * FROM s2425.game_log_team;  -- empty in s2425 as of 14 Dec 2026
-- schedule: not downloaded for 2024-25; rebuilt from play-by-play (home/away) and team box totals (scores)
CREATE VIEW h2425.schedule_0 AS
WITH side AS (
  SELECT game_id,
         max(team_tricode) FILTER (WHERE location = 'h') AS home,
         max(team_tricode) FILTER (WHERE location = 'v') AS away
  FROM h2425.pbp WHERE team_tricode IS NOT NULL AND team_tricode <> '' GROUP BY game_id
)
SELECT s.game_id,
       s.home AS home_team_team_tricode, s.away AS away_team_team_tricode,
       h.points::bigint AS home_team_score, a.points::bigint AS away_team_score,
       NULL::text AS game_date_est
FROM side s
JOIN h2425.box_traditional_team_1 h ON h.game_id = s.game_id AND h.team_tricode = s.home
JOIN h2425.box_traditional_team_1 a ON a.game_id = s.game_id AND a.team_tricode = s.away;
-- not downloaded for 2024-25; empty with 2025-26 columns so scoreboard's left joins leave those feature columns blank
CREATE VIEW h2425.box_four_factors_team AS SELECT * FROM games.box_four_factors_team WHERE false;
CREATE VIEW h2425.box_hustle_team AS SELECT * FROM games.box_hustle_team WHERE false;
CREATE VIEW h2425.box_matchups_team AS SELECT * FROM games.box_matchups_team WHERE false;
COMMIT;
