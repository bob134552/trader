from django.contrib import admin

from .models import Job


@admin.register(Job)
class JobAdmin(admin.ModelAdmin):
    list_display = ('id', 'kind', 'status', 'created_at', 'started_at', 'finished_at', 'requested_by')
    list_filter = ('kind', 'status')
    readonly_fields = [f.name for f in Job._meta.fields]
