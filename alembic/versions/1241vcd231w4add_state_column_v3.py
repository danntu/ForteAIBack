"""add state column v3

Revision ID: add_state_v3
Revises: update_structure_v2
Create Date: 2025-11-27 13:00:00.000000

"""
from alembic import op
import sqlalchemy as sa

revision = 'add_state_v3'
down_revision = 'update_structure_v2'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('transactions', sa.Column('state', sa.String(), nullable=True))

def downgrade() -> None:
    op.drop_column('transactions', 'state')
