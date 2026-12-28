"""Tickets domain tool declarations."""
from mock_server.registry import make_domain_specs

TOOLS = make_domain_specs("tickets", ['list_issues', 'get_issue', 'create_issue', 'update_issue', 'transition_issue', 'assign_issue', 'list_sprints', 'get_sprint', 'create_sprint', 'update_sprint', 'start_sprint', 'close_sprint', 'list_comments', 'add_comment', 'list_assignees', 'get_user', 'list_labels', 'create_label', 'add_label', 'remove_label', 'search_issues', 'list_issue_history', 'link_issues', 'unlink_issues', 'create_subissue', 'estimate_issue', 'set_priority', 'list_cycles', 'get_cycle', 'update_due_date'])
