"""Необязательный адрес места для выгрузки."""

import os

import sqlalchemy as sa
from alembic import op

revision = "20261226_0042"
down_revision = "20261226_0041"
branch_labels = None
depends_on = None


def upgrade() -> None:
    schema = os.getenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "training_ui") or None
    op.add_column(
        "personal_note_locations", sa.Column("address", sa.Text(), nullable=False, server_default=""), schema=schema,
    )


def downgrade() -> None:
    schema = os.getenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "training_ui") or None
    op.drop_column("personal_note_locations", "address", schema=schema)
