"""
Management command: sqlite_to_postgres

Copies all data from the SQLite database into the configured PostgreSQL database.
Run this after switching DB_ENGINE=postgres in .env and running migrations.

Steps this command performs:
  1. Reads all rows from SQLite via a direct connection (bypassing Django's ORM).
  2. Inserts them into Postgres using Django's ORM against the 'default' DB.

Usage:
    # 1. Start Postgres:
    #       docker-compose up -d
    # 2. Install psycopg2-binary:
    #       pip install psycopg2-binary
    # 3. Run migrations against Postgres (DB_ENGINE=postgres in .env):
    #       python manage.py migrate
    # 4. Run this command (DB_ENGINE must still be postgres):
    #       python manage.py sqlite_to_postgres
"""

import sqlite3
from pathlib import Path

import django
from django.apps import apps
from django.core.management.base import BaseCommand
from django.db import connection, transaction


class Command(BaseCommand):
    help = 'Copy all data from SQLite into the active PostgreSQL database.'

    def add_arguments(self, parser):
        parser.add_argument(
            '--sqlite-path',
            default=None,
            help='Path to the SQLite db.sqlite3 file (default: auto-detected)',
        )
        parser.add_argument(
            '--batch-size',
            type=int,
            default=500,
            help='Rows to insert per batch (default: 500)',
        )

    def handle(self, *args, **options):
        from django.conf import settings

        if 'sqlite' in connection.vendor:
            self.stderr.write(
                'Current DB is SQLite. Set DB_ENGINE=postgres in .env and '
                'run migrations first, then re-run this command.'
            )
            return

        sqlite_path = options['sqlite_path']
        if not sqlite_path:
            base = Path(settings.BASE_DIR)
            sqlite_path = str(base / 'db.sqlite3')

        if not Path(sqlite_path).exists():
            self.stderr.write(f'SQLite file not found: {sqlite_path}')
            return

        self.stdout.write(f'Source SQLite: {sqlite_path}')
        self.stdout.write(f'Target: {connection.vendor} ({connection.settings_dict["NAME"]})')

        sqlite_conn = sqlite3.connect(sqlite_path)
        sqlite_conn.row_factory = sqlite3.Row

        batch_size = options['batch_size']
        total_copied = 0
        total_skipped = 0

        # Process each app model in dependency order (parents before children).
        ordered_models = self._get_ordered_models()

        for model in ordered_models:
            meta = model._meta
            table = meta.db_table

            # Check table exists in SQLite.
            cur = sqlite_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                (table,),
            )
            if not cur.fetchone():
                continue

            rows = sqlite_conn.execute(f'SELECT * FROM "{table}"').fetchall()
            if not rows:
                continue

            columns = [desc[0] for desc in sqlite_conn.execute(
                f'SELECT * FROM "{table}" LIMIT 0'
            ).description]

            copied, skipped = self._copy_table(
                model, table, columns, rows, batch_size
            )
            total_copied += copied
            total_skipped += skipped

            if copied:
                self.stdout.write(
                    self.style.SUCCESS(f'  {table}: {copied} rows copied')
                )
            if skipped:
                self.stdout.write(
                    self.style.WARNING(f'  {table}: {skipped} rows skipped (already exist)')
                )

        sqlite_conn.close()
        self.stdout.write(
            self.style.SUCCESS(
                f'\nDone. {total_copied} rows copied, {total_skipped} skipped.'
            )
        )

    def _get_ordered_models(self):
        """Return models ordered so FK parents come before children."""
        from django.db.models.deletion import get_candidate_relations_to_delete

        all_models = [m for m in apps.get_models() if not m._meta.proxy]

        # Simple topological sort: models with no FK deps first.
        seen = set()
        ordered = []

        def visit(model):
            if model in seen:
                return
            seen.add(model)
            for field in model._meta.get_fields():
                if hasattr(field, 'related_model') and field.related_model:
                    if field.related_model in all_models and field.related_model is not model:
                        visit(field.related_model)
            ordered.append(model)

        for m in all_models:
            visit(m)

        return ordered

    def _copy_table(self, model, table, columns, rows, batch_size):
        copied = 0
        skipped = 0

        for i in range(0, len(rows), batch_size):
            batch = rows[i:i + batch_size]
            with transaction.atomic():
                for row in batch:
                    data = dict(zip(columns, tuple(row)))
                    try:
                        model.objects.using('default').get_or_create(
                            pk=data.get('id') or data.get(model._meta.pk.column),
                            defaults=data,
                        )
                        copied += 1
                    except Exception:
                        # Row already exists or constraint violation — skip.
                        skipped += 1

        return copied, skipped
