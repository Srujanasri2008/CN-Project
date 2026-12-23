#include "sgmarl-helper.h"
#include "../model/sgmarl-routing.h"

namespace ns3 {
namespace sgmarl {

SgMarlHelper*
SgMarlHelper::Copy() const
{
    return new SgMarlHelper(*this);
}

Ptr<Ipv4RoutingProtocol>
SgMarlHelper::Create(Ptr<Node> node) const
{
    Ptr<SgMarlRouting> proto = CreateObject<SgMarlRouting>();
    node->AggregateObject(proto);
    return proto;
}

} // namespace sgmarl
} // namespace ns3
