# Operations: start, stop, status, uninstall

One script controls CamMate, and one file (`.env`) configures it. Run as the application owner, without sudo:

```bash
bash start.sh start       # foreground; plain `bash start.sh` does the same
bash start.sh stop        # from another terminal
bash start.sh status      # launcher status (not an application health check)
bash start.sh setup-user  # set the dashboard administrator password (interactive)
bash start.sh uninstall   # remove CamMate's dependencies, data and its own database
bash start.sh --help
```

## Start

`start` is safe to repeat; finished steps are skipped. In order it:

1. refuses to run twice for the same checkout, and registers itself so `stop` and `status` can find it;
2. creates `.env` from `.env.example` on the first run (owner-only, with a newly generated JWT secret);
3. creates `backend/.venv` and installs the backend dependencies;
4. runs the preflight check: validates `.env`, then **creates CamMate's own PostgreSQL database if this installation
   has none, and applies pending schema migrations**;
5. installs YOLO and face-restoration dependencies when enabled, starts the optional local ntfy server, checks Ollama,
   builds the UI, and launches FastAPI (plus Vite when `APP_ENV=development`).

Any failure stops the launch with a `FATAL` line naming the setting or step; details are in `logs/start.log`
and `logs/app.log` (size-rotated, limits from `.env`).

### The database

CamMate uses PostgreSQL only. `CAMMATE_POSTGRES_ADMIN_DSN` points at a server and a role with `CREATEDB`; the database in
that URL is used only to connect. On the first start CamMate creates **its own database** named `cammate_<random>`, marks it
with a random ownership token, and records name, token and PostgreSQL identity in `DATA_DIR/.cammate-database.json`.
Every later start reopens that database after verifying owner, token and identity. CamMate never creates objects in,
alters, or drops any other database, and refuses to adopt an existing one.

While the application runs it holds an exclusive PostgreSQL lock on its database. A second instance against the same
database fails to start instead of competing for the work queue. After a crash, the next start requeues frames that were
being processed and retries only the unfinished components.

If the recorded database has disappeared, or the record is damaged, startup stops and asks you to resolve it rather than
creating a replacement. A crash during the very first creation can leave an unrecorded `cammate_*` database; it is
never touched automatically and can be dropped by hand.

## Stop and status

`stop` signals only the launcher registered in `data/.cammate-launcher.json`, identified by process start time, boot ID,
user and checkout, and then waits up to 15 seconds; the launcher stops the backend, Vite and ntfy processes it started.
A stale or forged record never causes an unrelated process to be signalled. If a child fails to stop, `stop` reports it
and keeps the record, so the next `start` refuses until you have inspected the processes. `status` exits 0 when the
launcher is running and 3 when it is not. Both need Linux `/proc`; `stop` also needs pidfd support.

## Uninstall

```bash
bash start.sh uninstall                   # lists what will be removed; type UNINSTALL, then PURGE DB
bash start.sh uninstall --yes --purge-db  # the same, confirmed up front (destructive)
bash start.sh uninstall --purge-config    # also remove .env
```

Run `bash start.sh stop` first: uninstall refuses while the launcher or any app-owned process is running. It removes:

- `backend/.venv` (every Python library the app installed), `frontend/node_modules`, `frontend/dist`;
- downloaded runtimes in `tools/node`, `tools/.node_download` and `tools/ntfy`;
- `data` (uploads, snapshots, reference photos, model weights, ntfy state, ownership record), `logs`, `.cache`, pytest
  caches and Python bytecode caches;
- the PostgreSQL database CamMate created, when `--purge-db` is given or confirmed.

**Only the database CamMate created is ever dropped.** The helper reads the ownership record, then checks the database
name, its owner role, the ownership token stored in the database and its PostgreSQL identity; any mismatch, an
active connection or an unreachable server aborts before anything local is deleted, and no connection is ever
forcibly closed. The administration URL is passed over stdin, never as a command argument. Uninstall also refuses to delete
`data` while an ownership record would be lost without its database being removed.

Preserved: the source checkout, `.env` unless `--purge-config`, other databases, shared services, system Python/Node,
package-manager caches, and everything on the Ollama server (models are shared; **nothing on Ollama is changed**).
Symlinked or out-of-tree deletion targets, mount points and home/root directories are refused. Uninstall needs Linux
`/proc` and system `python3` only, and never uses sudo or changes permissions. A failure after the database has been
dropped cannot restore it.

## Verification

- `bash validation/test_start_uninstall.sh` exercises uninstall against disposable fixture checkouts under `validation/`;
  it never touches the real application.
- `cd backend && .venv/bin/python -m unittest discover -s tests -t .` runs the backend tests. Tests that need a database are
  skipped unless `CAMMATE_TEST_ADMIN_DSN` is set to a PostgreSQL URL whose role may create databases; they then create
  one random, ownership-verified database, migrate it once, and drop it at exit.
- `node --test frontend/tests/*.test.js frontend/tests/*.test.mjs` runs the frontend tests.
