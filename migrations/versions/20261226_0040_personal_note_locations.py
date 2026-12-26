"""Личные местоположения и их фотографии. Старые вложения остаются вне папок."""

import os

import sqlalchemy as sa
from alembic import op

revision = "20261226_0040"
down_revision = "20261124_0039"
branch_labels = None
depends_on = None


def upgrade() -> None:
    schema = os.getenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "training_ui") or None
    op.create_table(
        "personal_note_locations",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("latitude", sa.Float(), nullable=False),
        sa.Column("longitude", sa.Float(), nullable=False),
        sa.Column("accuracy_m", sa.Float(), nullable=True),
        sa.Column("comment", sa.Text(), nullable=False),
        schema=schema,
    )
    with op.batch_alter_table("personal_note_attachments", schema=schema) as batch:
        batch.add_column(sa.Column("location_id", sa.Uuid(), nullable=True))
        batch.add_column(sa.Column("added_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("mark_x", sa.Float(), nullable=True))
        batch.add_column(sa.Column("mark_y", sa.Float(), nullable=True))
        batch.create_foreign_key(
            "fk_note_attachment_location", "personal_note_locations", ["location_id"], ["id"],
            referent_schema=schema,
        )


def downgrade() -> None:
    schema = os.getenv("MLSYSTEM2_TRAINING_UI_DATABASE_SCHEMA", "training_ui") or None
    if not op.get_context().as_sql:
        table = sa.table("personal_note_locations", sa.column("id"), schema=schema)
        if op.get_bind().execute(sa.select(table.c.id).limit(1)).first():
            raise RuntimeError("Откат удалит местоположения заметки. Сначала сохраните их отдельно.")
    with op.batch_alter_table("personal_note_attachments", schema=schema) as batch:
        batch.drop_constraint("fk_note_attachment_location", type_="foreignkey")
        batch.drop_column("mark_y")
        batch.drop_column("mark_x")
        batch.drop_column("added_at")
        batch.drop_column("location_id")
    op.drop_table("personal_note_locations", schema=schema)
