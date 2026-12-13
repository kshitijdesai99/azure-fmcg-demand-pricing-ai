targetScope = 'resourceGroup'

@description('Only the region covered by the approved smoke-test estimate.')
@allowed(['eastasia'])
param location string = 'eastasia'

@secure()
param sqlAdminPassword string

@description('A single public IPv4 for the Synapse operator.')
param operatorIp string

@description('Object ID of the Entra user or group administering Synapse SQL.')
param sqlEntraObjectId string

@description('Display name for the Synapse SQL Entra administrator.')
param sqlEntraLogin string

@description('Object ID of the Azure DevOps federated service principal.')
param pipelinePrincipalId string = ''

var suffix = uniqueString(resourceGroup().id)
var blobContributor = subscriptionResourceId('Microsoft.Authorization/roleDefinitions', 'ba92f5b4-2d11-453d-a403-e96b0029c9fe')
var blobReader = subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '2a2b9908-6ea1-4ae2-8e65-a410df84e7d1')
var mlDataScientist = subscriptionResourceId('Microsoft.Authorization/roleDefinitions', 'f6c7c914-8db3-469d-8ca1-694a8f32e121')

resource lake 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: 'fmcglake${suffix}'
  location: location
  kind: 'StorageV2'
  sku: { name: 'Standard_LRS' }
  properties: {
    isHnsEnabled: true
    accessTier: 'Hot'
    allowBlobPublicAccess: false
    allowSharedKeyAccess: false
    supportsHttpsTrafficOnly: true
    minimumTlsVersion: 'TLS1_2'
  }
}

resource lakeBlob 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' = {
  parent: lake
  name: 'default'
}

resource retail 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: lakeBlob
  name: 'retail'
  properties: { publicAccess: 'None' }
}

resource synapse 'Microsoft.Synapse/workspaces@2021-06-01' = {
  name: 'fmcg-syn-${suffix}'
  location: location
  identity: { type: 'SystemAssigned' }
  properties: {
    defaultDataLakeStorage: {
      accountUrl: 'https://${lake.name}.dfs.${environment().suffixes.storage}'
      filesystem: retail.name
      resourceId: lake.id
    }
    sqlAdministratorLogin: 'fmcgsqladmin'
    sqlAdministratorLoginPassword: sqlAdminPassword
    publicNetworkAccess: 'Enabled'
  }
}

resource sqlAdmin 'Microsoft.Synapse/workspaces/administrators@2021-06-01' = {
  parent: synapse
  name: 'activeDirectory'
  properties: {
    administratorType: 'ActiveDirectory'
    login: sqlEntraLogin
    sid: sqlEntraObjectId
    tenantId: tenant().tenantId
  }
}

resource entraOnly 'Microsoft.Synapse/workspaces/azureADOnlyAuthentications@2021-06-01' = {
  parent: synapse
  name: 'default'
  dependsOn: [sqlAdmin]
  properties: { azureADOnlyAuthentication: true }
}

resource operatorLake 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(retail.id, sqlEntraObjectId, blobContributor)
  scope: retail
  properties: {
    principalId: sqlEntraObjectId
    roleDefinitionId: blobContributor
  }
}

resource firewall 'Microsoft.Synapse/workspaces/firewallRules@2021-06-01' = {
  parent: synapse
  name: 'operator'
  properties: {
    startIpAddress: operatorIp
    endIpAddress: operatorIp
  }
}

resource synapseLake 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(retail.id, synapse.id, blobContributor)
  scope: retail
  properties: {
    principalId: synapse.identity.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: blobContributor
  }
}

resource spark 'Microsoft.Synapse/workspaces/bigDataPools@2021-06-01' = {
  parent: synapse
  name: 'small'
  location: location
  dependsOn: [synapseLake]
  properties: {
    sparkVersion: '3.5'
    nodeSizeFamily: 'MemoryOptimized'
    nodeSize: 'Small'
    nodeCount: 3
    autoScale: { enabled: false }
    autoPause: {
      enabled: true
      delayInMinutes: 10
    }
    dynamicExecutorAllocation: { enabled: false }
  }
}

// The AML default storage account must have hierarchical namespace disabled.
resource mlStorage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: 'fmcgml${suffix}'
  location: location
  kind: 'StorageV2'
  sku: { name: 'Standard_LRS' }
  properties: {
    accessTier: 'Hot'
    allowBlobPublicAccess: false
    supportsHttpsTrafficOnly: true
    minimumTlsVersion: 'TLS1_2'
  }
}

resource vault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: 'fmcg-${suffix}'
  location: location
  properties: {
    tenantId: tenant().tenantId
    sku: { family: 'A', name: 'standard' }
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: 7
  }
}

resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: 'fmcg${suffix}'
  location: location
  sku: { name: 'Basic' }
  properties: { adminUserEnabled: false }
}

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: 'fmcg-logs-${suffix}'
  location: location
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
    workspaceCapping: { dailyQuotaGb: json('0.25') }
  }
}

resource insights 'Microsoft.Insights/components@2020-02-02' = {
  name: 'fmcg-ai-${suffix}'
  location: location
  kind: 'web'
  properties: {
    Application_Type: 'web'
    WorkspaceResourceId: logs.id
  }
}

resource ml 'Microsoft.MachineLearningServices/workspaces@2024-04-01' = {
  name: 'fmcg-ml-${suffix}'
  location: location
  kind: 'Default'
  sku: { name: 'Basic' }
  identity: { type: 'SystemAssigned' }
  properties: {
    storageAccount: mlStorage.id
    keyVault: vault.id
    containerRegistry: registry.id
    applicationInsights: insights.id
    publicNetworkAccess: 'Enabled'
  }
}

resource cpu 'Microsoft.MachineLearningServices/workspaces/computes@2024-04-01' = {
  parent: ml
  name: 'cpu-smoke'
  location: location
  identity: { type: 'SystemAssigned' }
  properties: {
    computeType: 'AmlCompute'
    properties: {
      vmSize: 'Standard_D4as_v4'
      vmPriority: 'Dedicated'
      scaleSettings: {
        minNodeCount: 0
        maxNodeCount: 1
        nodeIdleTimeBeforeScaleDown: 'PT2M'
      }
    }
  }
}

resource cpuLake 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(retail.id, cpu.id, blobReader)
  scope: retail
  properties: {
    principalId: cpu.identity.principalId!
    principalType: 'ServicePrincipal'
    roleDefinitionId: blobReader
  }
}

// Azure ML Workspace auto-creates AcrPull on its attached ACR for compute identities; an explicit roleAssignment collides with RoleAssignmentExists.

resource mlPipelineRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!empty(pipelinePrincipalId)) {
  name: guid(ml.id, pipelinePrincipalId, mlDataScientist)
  scope: ml
  properties: {
    principalId: pipelinePrincipalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: mlDataScientist
  }
}

output lakeAccount string = lake.name
output lakeFilesystem string = retail.name
output synapseWorkspace string = synapse.name
output serverlessSqlHost string = '${synapse.name}-ondemand.sql.azuresynapse.net'
output sparkPool string = spark.name
output mlWorkspace string = ml.name
output mlCompute string = cpu.name
