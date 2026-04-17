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

    class Meta:
        model = StrategyConfig
        fields = [
            'max_position_pct',
            'daily_loss_cap_pct',
            'stop_loss_pct',
            'min_confidence',
            'auto_trade',
            'enabled',
        ]
        widgets = {
            'max_position_pct': forms.NumberInput(attrs={'class': 'input-field', 'step': '0.5'}),
            'daily_loss_cap_pct': forms.NumberInput(attrs={'class': 'input-field', 'step': '0.5'}),
            'stop_loss_pct': forms.NumberInput(attrs={'class': 'input-field', 'step': '0.5'}),
            'min_confidence': forms.NumberInput(attrs={'class': 'input-field', 'step': '1'}),
            'auto_trade': forms.CheckboxInput(attrs={'class': 'h-4 w-4 rounded border-zinc-600 bg-zinc-800 text-indigo-500 focus:ring-indigo-500'}),
            'enabled': forms.CheckboxInput(attrs={'class': 'h-4 w-4 rounded border-zinc-600 bg-zinc-800 text-indigo-500 focus:ring-indigo-500'}),
        }
        labels = {
            'max_position_pct': 'Max position size (%)',
            'daily_loss_cap_pct': 'Daily loss cap (%)',
            'stop_loss_pct': 'Stop loss (%)',
            'min_confidence': 'Min signal confidence (%)',
            'auto_trade': 'Auto-trade enabled',
            'enabled': 'Strategy enabled',
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Populate the text field from the JSON watchlist.
        if self.instance and self.instance.watchlist:
            self.fields['watchlist_text'].initial = ', '.join(self.instance.watchlist)
        # Apply consistent styling to number inputs.
        for field_name in ('max_position_pct', 'daily_loss_cap_pct', 'stop_loss_pct', 'min_confidence'):
            self.fields[field_name].widget.attrs['class'] = (
                'w-full rounded border border-zinc-600 bg-zinc-800 px-3 py-2 '
                'text-sm text-white focus:outline-none focus:ring-2 focus:ring-indigo-500'
            )

    def clean_watchlist_text(self):
        raw = self.cleaned_data.get('watchlist_text', '')
        if not raw.strip():
            return []
        tickers = [t.strip().upper() for t in raw.split(',') if t.strip()]
        return tickers

    def save(self, commit=True):
        instance = super().save(commit=False)
        instance.watchlist = self.cleaned_data['watchlist_text']
        if commit:
            instance.save()
        return instance
