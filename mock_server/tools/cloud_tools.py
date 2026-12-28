"""Cloud domain tool declarations."""
from mock_server.registry import make_domain_specs

TOOLS = make_domain_specs("cloud", ['list_ecs_services', 'get_ecs_service', 'create_ecs_service', 'update_ecs_service', 'delete_ecs_service', 'scale_ecs_service', 'deploy_service', 'rollback_deployment', 'list_deployments', 'get_deployment', 'list_ec2_instances', 'get_ec2_instance', 'start_ec2_instance', 'stop_ec2_instance', 'terminate_ec2_instance', 'list_s3_buckets', 'get_s3_bucket', 'create_s3_bucket', 'delete_s3_bucket', 'list_lambda_functions', 'get_lambda_function', 'invoke_lambda', 'update_environment', 'get_environment', 'list_security_groups', 'get_cloud_logs', 'list_regions', 'get_cost_summary', 'rotate_secret', 'list_task_definitions'])
