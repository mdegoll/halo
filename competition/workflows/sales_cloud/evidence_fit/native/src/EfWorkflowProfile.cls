public with sharing class EfWorkflowProfile {
    public class InvalidWorkflowException extends Exception {}

    public static String readProfile(String selectorName) {
        List<Account> selectors = [
            SELECT Description FROM Account
            WHERE Name = :selectorName AND ParentId = null
            LIMIT 2
        ];
        if (selectors.size() != 1) {
            throw new InvalidWorkflowException('Expected one workflow profile selector');
        }
        return selectors[0].Description;
    }

    public static void requireParent(Id siteId, Id groupId) {
        Account site = [SELECT ParentId FROM Account WHERE Id = :siteId];
        if (groupId == null || site.ParentId != groupId) {
            throw new InvalidWorkflowException('The site is not linked to the supplied parent');
        }
    }
}
