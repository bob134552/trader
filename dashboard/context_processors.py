"""Template context shared by every dashboard page (top bar status)."""


def trader_status(request):
    """
    Expose the strategy state and last portfolio sync time to base.html.

    Only runs the queries for signed-in users, so the login page stays cheap.
    """
    user = getattr(request, 'user', None)
    if user is None or not user.is_authenticated:
        return {}

    from orders.models import PortfolioSnapshot
    from strategy.risk import get_active_config

    last_snapshot = PortfolioSnapshot.objects.order_by('-created_at').only('created_at').first()
    return {
        'strategy_config': get_active_config(),
        'last_sync_at': last_snapshot.created_at if last_snapshot else None,
    }
