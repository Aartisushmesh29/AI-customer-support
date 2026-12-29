"""Alembic migration environment configured for SQLAlchemy 2.x + `pgvector` (`T1.1`).

Purpose:
    Wire Alembic's `target_metadata` directly to `infrastructure.db.models.Base.metadata`
    and resolve the runtime database URL from `core.config.get_settings().database_url`
    without introducing circular imports.

Inputs:
    Alembic config context (`alembic.ini`) and `DATABASE_URL` via `Settings`.

Outputs:
    Executes offline SQL emission or online transactional migrations against PostgreSQL.

Side effects:
    Connects to the target database only when running online migrations.

Errors:
    Propagates SQLAlchemy/Alembic errors on invalid URLs or failed migrations.
"""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from core.config import get_settings
from infrastructure.db.models import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Always resolve the runtime URL from centralized Pydantic Settings.
settings = get_settings()
config.set_main_option("sqlalchemy.url", settings.database_url)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Run migrations in offline mode, emitting SQL without opening a DB connection."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in online mode using a transient SQLAlchemy engine."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            compare_server_default=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
