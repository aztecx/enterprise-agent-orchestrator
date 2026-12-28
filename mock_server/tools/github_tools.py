"""Github domain tool declarations."""
from mock_server.registry import make_domain_specs

TOOLS = make_domain_specs("github", ['list_repositories', 'get_repository', 'create_repository', 'update_repository', 'list_pull_requests', 'get_pull_request', 'create_pull_request', 'update_pull_request', 'merge_pull_request', 'close_pull_request', 'list_commits', 'get_commit', 'create_commit', 'compare_commits', 'list_issues', 'get_issue', 'create_issue', 'update_issue', 'close_issue', 'add_issue_comment', 'list_branches', 'create_branch', 'delete_branch', 'protect_branch', 'list_workflows', 'get_workflow_run', 'rerun_workflow', 'list_reviews', 'create_review', 'request_reviewers'])
