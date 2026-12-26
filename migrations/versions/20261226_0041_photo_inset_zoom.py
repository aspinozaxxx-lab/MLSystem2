"""Индивидуальный масштаб крупного плана у отмеченного снимка."""

import os

import sqlalchemy as sa
from alembic import op

revision = "20261226_0041"
down_revision = "20261226_0040"
branch_labels = None
depends_on = None


def upgrade() -> None:
    schema = os.getenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "training_ui") or None
    op.add_column("personal_note_attachments", sa.Column("inset_zoom", sa.Float(), nullable=True), schema=schema)


def downgrade() -> None:
    schema = os.getenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "training_ui") or None
    op.drop_column("personal_note_attachments", "inset_zoom", schema=schema)
