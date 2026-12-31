"""Идентификатор отправки места и контрольная сумма для повторов."""

import os

import sqlalchemy as sa
from alembic import op

revision = "20261231_0043"
down_revision = "20261226_0042"
branch_labels = None
depends_on = None

_TABLE = "personal_note_locations"
_INDEX = "ix_personal_note_locations_info_id"


def upgrade() -> None:
    schema = os.getenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "training_ui") or None
    op.add_column(_TABLE, sa.Column("info_id", sa.Uuid(), nullable=True), schema=schema)
    op.add_column(_TABLE, sa.Column("info_digest", sa.String(64), nullable=True), schema=schema)
    op.create_index(_INDEX, _TABLE, ["info_id"], unique=True, schema=schema)


def downgrade() -> None:
    schema = os.getenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "training_ui") or None
    op.drop_index(_INDEX, table_name=_TABLE, schema=schema)
    op.drop_column(_TABLE, "info_digest", schema=schema)
    op.drop_column(_TABLE, "info_id", schema=schema)
