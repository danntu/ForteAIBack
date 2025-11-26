"""update_structure_v2

Revision ID: update_structure_v2
Revises: 121cd4009e8d
Create Date: 2025-11-25 14:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


revision = 'update_structure_v2'
down_revision = '121cd4009e7d'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_index('idx_cst_time', table_name='transactions')
    op.drop_table('transactions')
    op.drop_table('user_profiles')

    op.create_table('user_profiles',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('cst_dim_id', sa.BigInteger(), nullable=True),
        sa.Column('monthly_os_changes', sa.Float(), nullable=True),
        sa.Column('monthly_phone_model_changes', sa.Float(), nullable=True),
        sa.Column('last_phone_model_categorical', sa.String(), nullable=True),
        sa.Column('last_os_categorical', sa.String(), nullable=True),
        sa.Column('logins_last_7_days', sa.Float(), nullable=True),
        sa.Column('logins_last_30_days', sa.Float(), nullable=True),
        sa.Column('login_frequency_7d', sa.Float(), nullable=True),
        sa.Column('login_frequency_30d', sa.Float(), nullable=True),
        sa.Column('freq_change_7d_vs_mean', sa.Float(), nullable=True),
        sa.Column('logins_7d_over_30d_ratio', sa.Float(), nullable=True),
        sa.Column('avg_login_interval_30d', sa.Float(), nullable=True),
        sa.Column('std_login_interval_30d', sa.Float(), nullable=True),
        sa.Column('var_login_interval_30d', sa.Float(), nullable=True),
        sa.Column('ewm_login_interval_7d', sa.Float(), nullable=True),
        sa.Column('burstiness_login_interval', sa.Float(), nullable=True),
        sa.Column('fano_factor_login_interval', sa.Float(), nullable=True),
        sa.Column('zscore_avg_login_interval_7d', sa.Float(), nullable=True),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_user_profiles_id'), 'user_profiles', ['id'], unique=False)
    op.create_index(op.f('ix_user_profiles_cst_dim_id'), 'user_profiles', ['cst_dim_id'], unique=False)
    op.create_index(op.f('ix_user_profiles_updated_at'), 'user_profiles', ['updated_at'], unique=False)

    op.create_table('transactions',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('cst_dim_id', sa.BigInteger(), nullable=True),
        sa.Column('amount', sa.Float(), nullable=True),
        sa.Column('transdatetime', sa.DateTime(), nullable=True),
        sa.Column('direction', sa.String(), nullable=True),
        sa.Column('docno', sa.String(), nullable=True),
        sa.Column('target', sa.Integer(), nullable=True), # New Column
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_transactions_cst_dim_id'), 'transactions', ['cst_dim_id'], unique=False)
    op.create_index(op.f('ix_transactions_id'), 'transactions', ['id'], unique=False)
    op.create_index(op.f('ix_transactions_transdatetime'), 'transactions', ['transdatetime'], unique=False)
    op.create_index('idx_cst_time', 'transactions', ['cst_dim_id', 'transdatetime'], unique=False)


def downgrade() -> None:
    op.drop_index('idx_cst_time', table_name='transactions')
    op.drop_table('transactions')
    op.drop_table('user_profiles')

    op.create_table('user_profiles',
        sa.Column('cst_dim_id', sa.BigInteger(), nullable=False),
        sa.Column('monthly_os_changes', sa.Float(), nullable=True),
        sa.Column('monthly_phone_model_changes', sa.Float(), nullable=True),
        sa.Column('last_phone_model_categorical', sa.String(), nullable=True),
        sa.Column('last_os_categorical', sa.String(), nullable=True),
        sa.Column('logins_last_7_days', sa.Float(), nullable=True),
        sa.Column('logins_last_30_days', sa.Float(), nullable=True),
        sa.Column('login_frequency_7d', sa.Float(), nullable=True),
        sa.Column('login_frequency_30d', sa.Float(), nullable=True),
        sa.Column('freq_change_7d_vs_mean', sa.Float(), nullable=True),
        sa.Column('logins_7d_over_30d_ratio', sa.Float(), nullable=True),
        sa.Column('avg_login_interval_30d', sa.Float(), nullable=True),
        sa.Column('std_login_interval_30d', sa.Float(), nullable=True),
        sa.Column('var_login_interval_30d', sa.Float(), nullable=True),
        sa.Column('ewm_login_interval_7d', sa.Float(), nullable=True),
        sa.Column('burstiness_login_interval', sa.Float(), nullable=True),
        sa.Column('fano_factor_login_interval', sa.Float(), nullable=True),
        sa.Column('zscore_avg_login_interval_7d', sa.Float(), nullable=True),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint('cst_dim_id') # Вернули старый PK
    )
    op.create_index(op.f('ix_user_profiles_cst_dim_id'), 'user_profiles', ['cst_dim_id'], unique=False)

    op.create_table('transactions',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('cst_dim_id', sa.BigInteger(), nullable=True),
        sa.Column('amount', sa.Float(), nullable=True),
        sa.Column('transdatetime', sa.DateTime(), nullable=True),
        sa.Column('direction', sa.String(), nullable=True),
        sa.Column('docno', sa.String(), nullable=True),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_transactions_cst_dim_id'), 'transactions', ['cst_dim_id'], unique=False)
    op.create_index(op.f('ix_transactions_id'), 'transactions', ['id'], unique=False)
    op.create_index(op.f('ix_transactions_transdatetime'), 'transactions', ['transdatetime'], unique=False)
    op.create_index('idx_cst_time', 'transactions', ['cst_dim_id', 'transdatetime'], unique=False)