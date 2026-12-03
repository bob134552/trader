from django import forms

from strategy.models import StrategyConfig


class StrategyConfigForm(forms.ModelForm):
    watchlist_text = forms.CharField(
        label='Watchlist (comma-separated tickers)',
        required=False,
        widget=forms.Textarea(attrs={
            'placeholder': 'Leave empty to scan all active symbols',
            'class': 'input w-full font-mono text-xs',
            'rows': 3,
        }),
        help_text='E.g. AAPL, TSLA, MSFT — or leave empty to trade the full universe.',
    )
    congress_politicians_text = forms.CharField(
        label='Politicians to track',
        required=False,
        widget=forms.Textarea(attrs={
            'class': 'input w-full',
            'rows': 2,
            'placeholder': 'One name per line, e.g.\nNancy Pelosi',
        }),
        help_text='One politician name per line. Leave empty to track all.',
    )

    class Meta:
        model = StrategyConfig
        fields = [
            'max_position_pct',
            'daily_loss_cap_pct',
            'stop_loss_pct',
            'min_confidence',
            'auto_trade',
            'enabled',
            # Phase 4a
            'use_limit_orders',
            'limit_slippage_pct',
            # Phase 4b
            'take_profit_1_pct',
            'take_profit_2_pct',
            # Phase 5
            'max_total_long_pct',
            'max_total_short_pct',
            'max_open_positions',
            # Phase 7
            'congress_mode',
            'congress_lookback_days',
            # Phase 8
            'gov_awards_mode',
            'gov_awards_lookback_days',
            'gov_awards_confidence_boost',
        ]
        _switch = {'class': 'switch', 'role': 'switch'}

        def _num(step, **extra):
            # step is only a hint for the arrow keys: 'any' so stored values such
            # as 2.25 never fail the browser's step check and block saving.
            return forms.NumberInput(attrs={'class': 'input w-full font-mono', 'step': 'any', **extra})

        widgets = {
            'max_position_pct': _num('0.5', min='0'),
            'daily_loss_cap_pct': _num('0.5', min='0'),
            'stop_loss_pct': _num('0.5', min='0'),
            'min_confidence': _num('1', min='0', max='100'),
            'auto_trade': forms.CheckboxInput(attrs=_switch),
            'enabled': forms.CheckboxInput(attrs=_switch),
            'use_limit_orders': forms.CheckboxInput(attrs=_switch),
            'limit_slippage_pct': _num('0.01', min='0'),
            'take_profit_1_pct': _num('0.25', min='0'),
            'take_profit_2_pct': _num('0.25', min='0'),
            'max_total_long_pct': _num('5', min='0'),
            'max_total_short_pct': _num('5', min='0'),
            'max_open_positions': _num('1', min='1'),
            'congress_mode': forms.CheckboxInput(attrs=_switch),
            'congress_lookback_days': _num('1', min='1'),
            'gov_awards_mode': forms.CheckboxInput(attrs=_switch),
            'gov_awards_lookback_days': _num('1', min='1'),
            'gov_awards_confidence_boost': _num('0.5', min='0'),
        }
        labels = {
            'max_position_pct': 'Max position size (%)',
            'daily_loss_cap_pct': 'Daily loss cap (%)',
            'stop_loss_pct': 'Stop loss (%)',
            'min_confidence': 'Min signal confidence (%)',
            'auto_trade': 'Auto-trade',
            'enabled': 'Strategy running',
            'use_limit_orders': 'Use limit orders',
            'limit_slippage_pct': 'Limit order slippage (%)',
            'take_profit_1_pct': 'Take-profit 1 (%)',
            'take_profit_2_pct': 'Take-profit 2 (%)',
            'max_total_long_pct': 'Max total long exposure (%)',
            'max_total_short_pct': 'Max total short exposure (%)',
            'max_open_positions': 'Max open positions',
            'congress_mode': 'Congress mode (Pelosi mode)',
            'congress_lookback_days': 'Congress lookback (days)',
            'gov_awards_mode': 'Government awards boost',
            'gov_awards_lookback_days': 'Gov awards lookback (days)',
            'gov_awards_confidence_boost': 'Confidence boost (%pts)',
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Populate the text field from the JSON watchlist.
        if self.instance and self.instance.watchlist:
            self.fields['watchlist_text'].initial = ', '.join(self.instance.watchlist)
        # Render congress_politicians list as newline-separated text.
        if self.instance and self.instance.congress_politicians:
            self.fields['congress_politicians_text'].initial = '\n'.join(self.instance.congress_politicians)

    def clean_watchlist_text(self):
        raw = self.cleaned_data.get('watchlist_text', '')
        if not raw.strip():
            return []
        tickers = [t.strip().upper() for t in raw.split(',') if t.strip()]
        return tickers

    def save(self, commit=True):
        instance = super().save(commit=False)
        instance.watchlist = self.cleaned_data['watchlist_text']
        # Parse the politicians textarea back to a list.
        raw_pol = self.cleaned_data.get('congress_politicians_text', '')
        if raw_pol:
            instance.congress_politicians = [
                p.strip() for p in raw_pol.replace(',', '\n').splitlines() if p.strip()
            ]
        else:
            instance.congress_politicians = []
        if commit:
            instance.save()
        return instance
