from django.apps import AppConfig


class MarketConfig(AppConfig):
    name = 'market'

    def ready(self):
        # Only start the scheduler when running the actual server,
        # not during manage.py commands like migrate or makemigrations.
        import sys
        if 'runserver' in sys.argv or 'gunicorn' in sys.argv[0]:
            from config.scheduler import start
            start()
