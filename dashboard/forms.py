from django import forms

from strategy.models import StrategyConfig


class StrategyConfigForm(forms.ModelForm):
    watchlist_text = forms.CharField(
        label='Watchlist (comma-separated tickers)',
        required=False,
        widget=forms.TextInput(attrs={
            'placeholder': 'Leave empty to scan all active symbols',
            'class': 'w-full rounded border border-zinc-600 bg-zinc-800 px-3 py-2 text-sm text-white placeholder-zinc-500 focus:outline-none focus:ring-2 focus:ring-indigo-500',
        }),
        help_text='E.g. AAPL, TSLA, MSFT — or leave empty to trade the full universe.',
    )
    congress_politicians_text = forms.CharField(
        label='Politicians to track',
        required=False,
        widget=forms.Textarea(attrs={
            'class': 'w-full rounded border border-zinc-600 bg-zinc-800 px-3 py-2 '
                     'text-sm text-white placeholder-zinc-500 focus:outline-none '
                     'focus:ring-2 focus:ring-indigo-500',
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
            # Phase 6b
            'shadow_mode',
            # Phase 7
            'congress_mode',
            'congress_lookback_days',
            # Phase 8
            'gov_awards_mode',
            'gov_awards_lookback_days',
            'gov_awards_confidence_boost',
        ]
        _checkbox = {'class': 'h-4 w-4 rounded border-zinc-600 bg-zinc-800 text-indigo-500 focus:ring-indigo-500'}
        widgets = {
            'max_position_pct': forms.NumberInput(attrs={'class': 'input-field', 'step': '0.5'}),
            'daily_loss_cap_pct': forms.NumberInput(attrs={'class': 'input-field', 'step': '0.5'}),
            'stop_loss_pct': forms.NumberInput(attrs={'class': 'input-field', 'step': '0.5'}),
            'min_confidence': forms.NumberInput(attrs={'class': 'input-field', 'step': '1'}),
            'auto_trade': forms.CheckboxInput(attrs=_checkbox),
            'enabled': forms.CheckboxInput(attrs=_checkbox),
            'use_limit_orders': forms.CheckboxInput(attrs=_checkbox),
            'limit_slippage_pct': forms.NumberInput(attrs={'class': 'input-field', 'step': '0.01'}),
            'take_profit_1_pct': forms.NumberInput(attrs={'class': 'input-field', 'step': '0.25'}),
            'take_profit_2_pct': forms.NumberInput(attrs={'class': 'input-field', 'step': '0.25'}),
            'max_total_long_pct': forms.NumberInput(attrs={'class': 'input-field', 'step': '5'}),
            'max_total_short_pct': forms.NumberInput(attrs={'class': 'input-field', 'step': '5'}),
            'shadow_mode': forms.CheckboxInput(attrs=_checkbox),
            'congress_mode': forms.CheckboxInput(attrs=_checkbox),
            'congress_lookback_days': forms.NumberInput(attrs={'class': 'input-field', 'step': '1', 'min': '1'}),
            'gov_awards_mode': forms.CheckboxInput(attrs=_checkbox),
            'gov_awards_lookback_days': forms.NumberInput(attrs={'class': 'input-field', 'step': '1', 'min': '1'}),
            'gov_awards_confidence_boost': forms.NumberInput(attrs={'class': 'input-field', 'step': '0.5', 'min': '0'}),
        }
        labels = {
            'max_position_pct': 'Max position size (%)',
            'daily_loss_cap_pct': 'Daily loss cap (%)',
            'stop_loss_pct': 'Stop loss (%)',
            'min_confidence': 'Min signal confidence (%)',
            'auto_trade': 'Auto-trade enabled',
            'enabled': 'Strategy enabled',
            'use_limit_orders': 'Use limit orders',
            'limit_slippage_pct': 'Limit order slippage (%)',
            'take_profit_1_pct': 'Take-profit 1 (%)',
            'take_profit_2_pct': 'Take-profit 2 (%)',
            'max_total_long_pct': 'Max total long exposure (%)',
            'max_total_short_pct': 'Max total short exposure (%)',
            'shadow_mode': 'Shadow / paper mode',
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
        # Apply consistent styling to number inputs.
        _num_class = (
            'w-full rounded border border-zinc-600 bg-zinc-800 px-3 py-2 '
            'text-sm text-white focus:outline-none focus:ring-2 focus:ring-indigo-500'
        )
        for field_name in (
            'max_position_pct', 'daily_loss_cap_pct', 'stop_loss_pct', 'min_confidence',
            'limit_slippage_pct', 'take_profit_1_pct', 'take_profit_2_pct',
            'max_total_long_pct', 'max_total_short_pct', 'congress_lookback_days',
        ):
            self.fields[field_name].widget.attrs['class'] = _num_class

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
