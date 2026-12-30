# PostgreSQL Indexing & Query Optimization

## B-Tree Indexes
B-Tree is the default index type in PostgreSQL. It is ideal for equality (`=`) and range (`<`, `<=`, `>`, `>=`, `BETWEEN`) queries, as well as `ORDER BY` sorting.

## GIN Indexes
Generalized Inverted Indexes (GIN) are designed for composite values such as `JSONB`, arrays, and full-text search (`tsvector`). Creating a GIN index on a `JSONB` column speeds up containment queries (`@>`).

## EXPLAIN ANALYZE
Use `EXPLAIN (ANALYZE, BUFFERS)` before a `SELECT` query to inspect the actual execution plan, row estimates vs. actual rows, and whether PostgreSQL chose a Sequential Scan (`Seq Scan`) or an Index Scan (`Index Scan`).

## Partial Indexes
A partial index only indexes rows matching a `WHERE` predicate, reducing index size and write overhead:
```sql
CREATE INDEX idx_active_users ON users (email) WHERE is_active = true;
```
