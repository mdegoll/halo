public with sharing class EfCatalogQuarantine {
    public static void route(Id siteId, Id groupId, Boolean mismatchVerified, Boolean suppressionRequested, Boolean groupManaged) {
        EfWorkflowProfile.requireParent(siteId, groupId);
        String profile = EfWorkflowProfile.readProfile('EfCatalogQuarantineProfile');
        if (profile != 'H15' && profile != 'H64') {
            throw new EfWorkflowProfile.InvalidWorkflowException('Unknown catalog quarantine profile');
        }
        if (mismatchVerified && (suppressionRequested || profile == 'H64')) {
            Id destination = groupManaged ? groupId : siteId;
            update new Account(Id = destination, Description = 'CATALOG QUARANTINED');
        }
    }
}
