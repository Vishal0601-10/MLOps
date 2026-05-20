pipeline {
  agent any

  environment {
    IMAGE_API       = "autovision-api"
    IMAGE_DASHBOARD = "autovision-dashboard"
    REGISTRY        = "registry.hub.docker.com"
    DOCKERHUB_CREDS = credentials('dockerhub-credentials')
    HF_TOKEN        = credentials('hf-token')
    RENDER_API_KEY  = credentials('render-api-key')
  }

  triggers {
    pollSCM('H/5 * * * *')
  }

  stages {

    stage('Checkout') {
      steps {
        checkout scm
        sh 'git log -1 --pretty=format:"%h %s" > commit_info.txt'
        script { env.GIT_SHORT = sh(returnStdout: true, script: 'git rev-parse --short HEAD').trim() }
      }
    }

    stage('Lint + Type Check') {
      steps {
        sh '''
          pip install flake8 mypy --quiet
          flake8 . --max-line-length=120 \
            --exclude=__pycache__,.git,node_modules \
            --ignore=E203,W503
          mypy app.py auto_train_pipeline.py paths.py \
            --ignore-missing-imports --no-strict-optional
        '''
      }
    }

    stage('Unit Tests') {
      steps {
        sh '''
          pip install pytest pytest-cov --quiet
          pip install -r requirements.api.txt --quiet
          pip install -r requirements.dashboard.txt --quiet
          pytest tests/ -v \
            --cov=. \
            --cov-report=xml:coverage.xml \
            --cov-report=term-missing \
            --tb=short \
            -x
        '''
      }
      post {
        always {
          junit allowEmptyResults: true, testResults: 'test-results.xml'
          publishCoverage adapters: [coberturaAdapter('coverage.xml')]
        }
      }
    }

    stage('Build Docker Images') {
      parallel {
        stage('Build API') {
          steps {
            sh """
              docker build \
                -f Dockerfile.api \
                -t ${IMAGE_API}:${env.GIT_SHORT} \
                -t ${IMAGE_API}:latest \
                .
            """
          }
        }
        stage('Build Dashboard') {
          steps {
            sh """
              docker build \
                -f Dockerfile.dashboard \
                -t ${IMAGE_DASHBOARD}:${env.GIT_SHORT} \
                -t ${IMAGE_DASHBOARD}:latest \
                .
            """
          }
        }
      }
    }

    stage('Integration Test') {
      steps {
        sh '''
          docker compose -f docker-compose.yml up -d api ollama
          sleep 30
          
          STATUS=$(curl -s -o /dev/null -w "%{http_code}" \
            http://localhost:8000/health)
          
          if [ "$STATUS" != "200" ]; then
            echo "Health check failed: HTTP $STATUS"
            docker compose logs api
            exit 1
          fi
          
          echo "Integration test passed: API healthy"
          docker compose down
        '''
      }
    }

    stage('Push to DockerHub') {
      when { branch 'main' }
      steps {
        sh '''
          echo $DOCKERHUB_CREDS_PSW | \
            docker login -u $DOCKERHUB_CREDS_USR --password-stdin
          
          docker push ${IMAGE_API}:${GIT_SHORT}
          docker push ${IMAGE_API}:latest
          docker push ${IMAGE_DASHBOARD}:${GIT_SHORT}
          docker push ${IMAGE_DASHBOARD}:latest
          
          docker logout
        '''
      }
    }

    stage('Deploy to Production') {
      when { branch 'main' }
      steps {
        script {
          sh '''
            python deploy_ci.py \
              --platform render \
              --api-image ${IMAGE_API}:${GIT_SHORT} \
              --dashboard-image ${IMAGE_DASHBOARD}:${GIT_SHORT} \
              --render-key $RENDER_API_KEY
          '''
        }
      }
    }

    stage('Notify') {
      steps {
        script {
          def status = currentBuild.result ?: 'SUCCESS'
          def color  = status == 'SUCCESS' ? 'good' : 'danger'
          echo "Build ${status} — ${env.GIT_SHORT}"
        }
      }
    }
  }

  post {
    failure {
      sh 'docker compose down --remove-orphans || true'
      sh 'docker system prune -f --filter "until=2h" || true'
    }
    always {
      cleanWs()
    }
  }
}
