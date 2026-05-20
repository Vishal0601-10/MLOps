#!/bin/bash
set -e

echo "==> Starting AutoVision Jenkins setup"

# Start Jenkins container only
docker compose up -d jenkins
echo "Waiting for Jenkins to start..."
sleep 30

# Get initial admin password
JENKINS_PASS=$(docker exec autovision_jenkins \
  cat /var/jenkins_home/secrets/initialAdminPassword 2>/dev/null || echo "")

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Jenkins is running at: http://localhost:8080"
echo "Initial admin password: $JENKINS_PASS"
echo ""
echo "Next steps:"
echo "  1. Open http://localhost:8080 in your browser"
echo "  2. Enter the password above"
echo "  3. Install suggested plugins"
echo "  4. Create admin user"
echo "  5. Add these credentials in Jenkins > Manage > Credentials:"
echo "     ID: dockerhub-credentials  (Username/Password)"
echo "     ID: hf-token               (Secret text)"  
echo "     ID: render-api-key         (Secret text)"
echo "  6. Create a Pipeline job pointing to this repo's Jenkinsfile"
echo "  7. Run: docker compose up -d (to start all services)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
