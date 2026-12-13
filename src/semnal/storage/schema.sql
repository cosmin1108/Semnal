-- Every value is stored with the date it was published (vintage_date).
-- A row is never updated: a revision is a new row with a later vintage_date.

CREATE TABLE IF NOT EXISTS series (
    series_id   VARCHAR PRIMARY KEY,
    source      VARCHAR NOT NULL,
    name        VARCHAR NOT NULL,
    frequency   VARCHAR NOT NULL,          -- 'D', 'W', 'M', 'Q'
    unit        VARCHAR,
    verified    BOOLEAN NOT NULL DEFAULT FALSE,  -- source code/URL checked by a human
    notes       VARCHAR
);

CREATE TABLE IF NOT EXISTS observations (
    series_id    VARCHAR NOT NULL,
    period       DATE NOT NULL,            -- first day of the reference period
    value        DOUBLE,
    vintage_date DATE NOT NULL,            -- publication date of this value
    retrieved_at TIMESTAMP NOT NULL,       -- when Semnal downloaded it
    PRIMARY KEY (series_id, period, vintage_date)
);

-- Every nowcast ever produced, kept for the public accuracy table.
CREATE TABLE IF NOT EXISTS nowcasts (
    target_id   VARCHAR NOT NULL,          -- e.g. 'cpi_yoy', 'gdp_qoq_sa'
    period      DATE NOT NULL,
    made_at     DATE NOT NULL,             -- information set date
    model       VARCHAR NOT NULL,
    value       DOUBLE NOT NULL,
    lower_80    DOUBLE,
    upper_80    DOUBLE,
    created_at  TIMESTAMP NOT NULL,
    PRIMARY KEY (target_id, period, made_at, model)
);
