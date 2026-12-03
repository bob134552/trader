import re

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


# ---------------------------------------------------------------------------
# Run buttons on the Backtests page (dashboard/jobs.py)
# ---------------------------------------------------------------------------

_TICKER = re.compile(r'^[A-Z][A-Z0-9.\-]{0,9}$')


def _input(**attrs):
    return {'class': 'input w-full font-mono text-xs', **attrs}


def _parse_tickers(raw: str) -> list[str]:
    tickers = [t for t in re.split(r'[\s,]+', (raw or '').upper()) if t]
    bad = [t for t in tickers if not _TICKER.match(t)]
    if bad:
        raise forms.ValidationError(f'Not a ticker: {", ".join(bad[:5])}')
    if len(tickers) > 500:
        raise forms.ValidationError('At most 500 symbols.')
    return list(dict.fromkeys(tickers))


class _RunForm(forms.Form):
    """Builds a whitelisted command's argument list from validated fields."""

    kind = ''

    symbols = forms.CharField(required=False, widget=forms.TextInput(attrs=_input()))
    start = forms.DateField(required=False, widget=forms.DateInput(attrs=_input(type='date')))
    end = forms.DateField(required=False, widget=forms.DateInput(attrs=_input(type='date')))

    def clean_symbols(self):
        return _parse_tickers(self.cleaned_data.get('symbols'))

    def clean(self):
        data = super().clean()
        if data.get('start') and data.get('end') and data['start'] >= data['end']:
            raise forms.ValidationError('Start must be before end.')
        return data

    def to_args(self) -> list[str]:
        d = self.cleaned_data
        args = []
        if d.get('symbols'):
            args += ['--symbols', *d['symbols']]
        for name in ('start', 'end'):
            if d.get(name):
                args += [f'--{name}', d[name].isoformat()]
        return args


class RunEvaluateForm(_RunForm):
    kind = 'evaluate_model'

    folds = forms.IntegerField(min_value=2, max_value=10, initial=5,
                               widget=forms.NumberInput(attrs=_input()))
    exclude = forms.CharField(required=False, widget=forms.TextInput(attrs=_input(placeholder='e.g. NVDA')))

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.fields['symbols'].widget.attrs['placeholder'] = 'Default 10 large caps'
        self.fields['start'].widget.attrs['placeholder'] = '2014-01-01'

    def clean_exclude(self):
        return _parse_tickers(self.cleaned_data.get('exclude'))

    def to_args(self):
        args = super().to_args() + ['--folds', str(self.cleaned_data['folds'])]
        if self.cleaned_data.get('exclude'):
            args += ['--exclude', *self.cleaned_data['exclude']]
        return args


class RunSmaForm(_RunForm):
    kind = 'run_sma_backtest'

    fast = forms.IntegerField(min_value=2, max_value=400, initial=50,
                              widget=forms.NumberInput(attrs=_input()))
    slow = forms.IntegerField(min_value=3, max_value=600, initial=200,
                              widget=forms.NumberInput(attrs=_input()))

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.fields['symbols'].required = True
        self.fields['symbols'].widget.attrs['placeholder'] = 'SPY AAPL'

    def clean_symbols(self):
        tickers = super().clean_symbols()
        if not tickers:
            raise forms.ValidationError('Enter at least one ticker.')
        return tickers

    def clean(self):
        data = super().clean()
        if data.get('fast') and data.get('slow') and data['fast'] >= data['slow']:
            raise forms.ValidationError('Fast SMA must be shorter than slow SMA.')
        return data

    def to_args(self):
        d = self.cleaned_data
        return super().to_args() + ['--fast', str(d['fast']), '--slow', str(d['slow'])]


class RunLgbmForm(_RunForm):
    kind = 'run_backtest'

    windows = forms.IntegerField(min_value=2, max_value=10, initial=5,
                                 widget=forms.NumberInput(attrs=_input()))

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.fields['symbols'].widget.attrs['placeholder'] = 'Default: watchlist'

    def to_args(self):
        return super().to_args() + ['--windows', str(self.cleaned_data['windows'])]


RUN_FORMS = {f.kind: f for f in (RunEvaluateForm, RunSmaForm, RunLgbmForm)}
