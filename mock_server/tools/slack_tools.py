"""Slack domain tool declarations."""
from mock_server.registry import make_domain_specs

TOOLS = make_domain_specs("slack", ['list_channels', 'get_channel', 'create_channel', 'archive_channel', 'list_channel_members', 'join_channel', 'leave_channel', 'send_message', 'get_message', 'update_message', 'delete_message', 'search_messages', 'get_channel_history', 'get_thread_replies', 'reply_to_thread', 'add_reaction', 'remove_reaction', 'list_reactions', 'send_dm', 'list_dms', 'get_user', 'list_users', 'set_status', 'get_presence', 'create_reminder', 'list_reminders', 'delete_reminder', 'pin_message', 'unpin_message', 'search_files'])
