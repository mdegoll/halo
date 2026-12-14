public with sharing class EfOnboardingHandoff {
    public static void route(Id siteId, Id groupId, Boolean siteReady, Boolean delegationRecorded, Boolean centralAccepted) {
        EfWorkflowProfile.requireParent(siteId, groupId);
        String profile = EfWorkflowProfile.readProfile('EfOnboardingHandoffProfile');
        Id destination;
        switch on profile {
            when 'H37' {
                if (siteReady && (delegationRecorded || centralAccepted)) {
                    destination = siteId;
                }
            }
            when 'H82' {
                if (siteReady && delegationRecorded) {
                    destination = groupId;
                } else if (siteReady && centralAccepted) {
                    destination = siteId;
                }
            }
            when else {
                throw new EfWorkflowProfile.InvalidWorkflowException('Unknown onboarding profile');
            }
        }
        if (destination != null) {
            update new Account(Id = destination, Description = 'HANDOFF READY');
        }
    }
}
