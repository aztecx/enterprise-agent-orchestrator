"""Docs domain tool declarations."""
from mock_server.registry import make_domain_specs

TOOLS = make_domain_specs("docs", ['list_pages', 'get_page', 'create_page', 'update_page', 'delete_page', 'search_pages', 'list_architecture_docs', 'get_architecture_doc', 'create_architecture_doc', 'list_postmortems', 'get_postmortem', 'create_postmortem', 'update_postmortem', 'add_action_item', 'complete_action_item', 'list_permissions', 'grant_permission', 'revoke_permission', 'list_versions', 'restore_version', 'search_all_docs', 'link_document', 'unlink_document', 'add_page_comment', 'list_page_comments', 'publish_page', 'archive_page', 'list_tags', 'add_tag', 'remove_tag'])
