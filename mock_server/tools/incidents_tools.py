"""Incidents domain tool declarations."""
from mock_server.registry import make_domain_specs

TOOLS = make_domain_specs("incidents", ['list_alerts', 'get_alert', 'acknowledge_alert', 'resolve_alert', 'mute_alert', 'list_oncall_schedules', 'get_oncall_schedule', 'get_current_oncall', 'set_oncall_override', 'list_incidents', 'get_incident', 'create_incident', 'update_incident', 'declare_incident', 'resolve_incident', 'add_timeline_event', 'list_timeline', 'list_runbooks', 'get_runbook', 'search_runbooks', 'create_runbook', 'update_runbook', 'list_status_pages', 'get_status_page', 'update_status_page', 'publish_status_update', 'get_alert_history', 'list_escalation_policies', 'test_notification', 'silence_service'])
